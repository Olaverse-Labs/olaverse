"""
MIST-QG-Instruct: questions to order, on your own machine.

Exam items from teaching material, lesson quizzes, and coaching questions on a
student's story. The prompts are the ones the models were trained on, so callers
pass plain material and get Python objects back. ``olaverse.Client`` has the same
three jobs on the hosted API, which also checks the answers.

Requires: pip install olaverse[deeplearning]
"""
from __future__ import annotations

import json
import re
import warnings
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from olaverse import registry
from olaverse.llm.mist_tasks import _pick_device, _require_transformers

__all__ = ["MISTQuestionWriter", "QW_LANGUAGES"]

#: Languages MIST-QG-Instruct was trained on: ISO 639-3 -> the name its prompts use.
QW_LANGUAGES = {
    "eng": "English", "fra": "French", "swe": "Swedish", "pcm": "Nigerian Pidgin", "spa": "Spanish", "por": "Portuguese",
    "deu": "German", "ita": "Italian", "nld": "Dutch", "rus": "Russian", "pol": "Polish", "ukr": "Ukrainian",
    "tur": "Turkish", "ara": "Arabic", "fas": "Persian", "hin": "Hindi", "ben": "Bengali", "urd": "Urdu",
    "ind": "Indonesian", "vie": "Vietnamese", "tha": "Thai", "zho": "Chinese", "jpn": "Japanese", "kor": "Korean",
    "tam": "Tamil", "tel": "Telugu", "swa": "Swahili", "amh": "Amharic", "hau": "Hausa", "yor": "Yoruba", "ibo": "Igbo",
    "zul": "Zulu", "som": "Somali", "afr": "Afrikaans",
}
_ISO1 = {"en": "eng", "fr": "fra", "sv": "swe", "es": "spa", "pt": "por", "de": "deu", "it": "ita", "nl": "nld",
         "ru": "rus", "pl": "pol", "uk": "ukr", "tr": "tur", "ar": "ara", "fa": "fas", "hi": "hin", "bn": "ben",
         "ur": "urd", "id": "ind", "vi": "vie", "th": "tha", "zh": "zho", "ja": "jpn", "ko": "kor", "ta": "tam",
         "te": "tel", "sw": "swa", "am": "amh", "ha": "hau", "yo": "yor", "ig": "ibo", "zu": "zul", "so": "som",
         "af": "afr"}
# Fewer than half the exam items in these passed the check on the model card.
_WEAK = {"pol", "hin", "ben", "urd", "tha", "tam", "tel", "swa", "amh", "hau", "yor", "ibo", "zul", "som"}

_SECTION_CHARS = 3500    # training sources were at most about this long
_PER_CALL = 5            # items per prompt, as trained
_MAX_CHARS = 12_000      # a lesson or a draft
_COACH_ASK = 6           # the usual count in training; repeats are dropped afterwards

_EXAM_ASK = {
    "mcq": "multiple-choice questions with exactly {k} options and ONE correct answer",
    "true_false": "true/false statements (a balance of true and false; false ones are plausible misconceptions)",
    "fill_gap": "fill-in-the-gap sentences: replace one key term with ____ ; only one term should fit",
    "short_answer": "short-answer questions with a model answer and marking points",
    "questions": "open questions that the passage answers, all testing different points",
}
_EXAM_FIELDS = {
    "mcq": '{"question","working","options":[...],"answer":"A".., "explanation","difficulty"}',
    "true_false": '{"statement","working","answer":true|false,"explanation","difficulty"}',
    "fill_gap": '{"sentence" (with ____),"answer","also_accept":[...],"explanation","difficulty"}',
    "short_answer": '{"question","model_answer","marking_points":[...],"difficulty"}',
    "questions": '{"question"}',
}
_STYLES = {
    "mix": "Mix stem styles: unfinished sentences to complete, direct questions, an occasional 'which is NOT' item, and "
           "calculations where the topic allows.",
    "completion": "Write every stem as an unfinished sentence that the correct option completes.",
    "direct": "Write every stem as a direct question.",
    "negative": "Every item asks which option is NOT true or does NOT apply; put the word for NOT in capitals where the "
                "script has them.",
    "application": "Every item presents a short new situation or calculation to which the student applies the idea; no "
                   "pure recall.",
}
_EXAM_SYSTEM = (
    "You are an experienced secondary-school examiner. You write original practice items for students aged 14 to 19.\n"
    "Facts and arithmetic must be right. Items stand alone: the student never sees the source, so never mention a "
    "passage, text or author, and test general subject knowledge, not details peculiar to the source. No two items "
    "test the same point. Options are plausible, similar in length and all different; vary the position of the correct "
    "one; no letters in front of options. Do any working first and make the answer match it.")
_OPTION_RULE = ("All options are similar in length, so the right one doesn't stand out, and it is put in fresh words "
                "rather than copied from the source.")
_ANSWER_RULE = ("The model answer includes every key step or condition the source gives for the question, and "
                "each marking point is one of them.")
_QUIZ_FIELDS = {
    "mcq": '{"type":"mcq","question","options":[...],"answer":"A"..}',
    "mcq_multi": '{"type":"mcq_multi","question","options":[...],"answers":["A","C"..]}',
    "fill_gap": '{"type":"fill_gap","sentence" (with ____),"answer","also_accept":[...]}',
    "short_answer": '{"type":"short_answer","question","model_answer","marking_points":[...]}',
    "match": '{"type":"match","question","pairs":[[left,right],...]}',
    "order": '{"type":"order","question","in_order":[...]}',
}
_QUIZ_NAMES = {"mcq": "multiple choice", "mcq_multi": "multiple choice with more than one correct answer",
               "fill_gap": "fill the gap", "short_answer": "short answer", "order": "put in order", "match": "matching"}
_COACH_SYSTEM = (
    "You coach young writers by asking questions about their own draft. The student decides everything about the "
    "story. A question may only point at something the draft already says and ask the student about it. Never suggest "
    "or presuppose an event, feeling, motive, difficulty, danger, solution, character, object or detail that is not in "
    "the draft: not as an example, a hint, a describing word or an either/or choice. Do not describe the story with "
    "words the draft does not support (such as hard, scary, exciting or sad, unless the draft says so). Never write "
    "story text. Never criticise.\n"
    'Reply with JSON only: {"goal":{"evidence","status"},"obstacle":{...},"cause_effect":{...},'
    '"questions":[{"focus":"goal"|"obstacle"|"cause_effect","question"}]}.')


def _language(value: str) -> Tuple[str, str]:
    key = str(value or "").strip().lower()
    code = _ISO1.get(key, key)
    code = next((c for c, name in QW_LANGUAGES.items() if name.lower() == key), code)
    if code not in QW_LANGUAGES:
        raise ValueError(f"Unsupported language {value!r}. Use one of: "
                         + ", ".join(f"{c} ({n})" for c, n in QW_LANGUAGES.items()))
    return code, QW_LANGUAGES[code]


def _choice(name: str, value: str, allowed) -> None:
    if value not in allowed:
        raise ValueError(f"{name} must be one of {', '.join(allowed)}, not {value!r}")


def _text(name: str, value: Optional[str], limit: Optional[int] = None) -> str:
    value = (value or "").strip()
    if not value:
        raise ValueError(f"{name} is empty")
    if limit and len(value) > limit:
        raise ValueError(f"{name} is {len(value):,} characters; the limit is {limit:,}")
    return value


def _sections(source: str, size: int = _SECTION_CHARS) -> List[str]:
    """Split at paragraphs, then sentence ends, then anywhere, into pieces of at most ``size`` characters."""
    pieces: List[str] = []
    for para in re.split(r"\n\s*\n", source.strip()):
        para = para.strip()
        while len(para) > size:
            cut = max(para.rfind(m, 0, size) for m in (". ", "! ", "? ", "。", "؟ ", "। ", "\n"))
            cut = cut + 1 if cut > size // 3 else size
            pieces.append(para[:cut].strip())
            para = para[cut:].strip()
        if para:
            pieces.append(para)
    out: List[str] = []
    for p in pieces:
        if out and len(out[-1]) + 2 + len(p) <= size:
            out[-1] += "\n\n" + p
        else:
            out.append(p)
    return out


def _plan(sections: int, n: int) -> List[Tuple[int, int]]:
    """(section, items) for each prompt: spread evenly over the source, at most five a prompt."""
    if n < sections:
        return [(round(i * (sections - 1) / (n - 1)) if n > 1 else sections // 2, 1) for i in range(n)]
    plan = []
    for s in range(sections):
        k = n // sections + (1 if s < n % sections else 0)
        calls = -(-k // _PER_CALL)
        plan += [(s, k // calls + (1 if j < k % calls else 0)) for j in range(calls)]
    return plan


def _parse(text: str) -> Optional[Dict[str, Any]]:
    """The JSON object in an answer, or ``None``."""
    start = text.find("{")
    if start < 0:
        return None
    try:
        data = json.JSONDecoder(strict=False).raw_decode(text[start:])[0]
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def _sound(item: Any, kind: str) -> bool:
    """Whether an item has what its type needs. This doesn't check that the answer is right."""
    if not isinstance(item, dict):
        return False
    stem = item.get({"true_false": "statement", "fill_gap": "sentence"}.get(kind, "question"))
    if not isinstance(stem, str) or not stem.strip():
        return False
    if kind in ("mcq", "mcq_multi"):
        options = item.get("options")
        if not isinstance(options, list) or len(options) < 2 or len({str(o).strip() for o in options}) != len(options):
            return False
        keys = [item.get("answer")] if kind == "mcq" else item.get("answers")
        letters = "ABCDEFGH"[:len(options)]
        return isinstance(keys, list) and bool(keys) and all(isinstance(a, str) and len(a) == 1 and a in letters
                                                             for a in keys)
    if kind == "true_false":
        return isinstance(item.get("answer"), bool)
    if kind == "fill_gap":
        return "__" in stem and bool(str(item.get("answer") or "").strip())
    if kind == "short_answer":
        return bool(str(item.get("model_answer") or "").strip())
    if kind == "match":
        pairs = item.get("pairs")
        return isinstance(pairs, list) and len(pairs) > 1 and all(isinstance(p, list) and len(p) == 2 for p in pairs)
    if kind == "order":
        return isinstance(item.get("in_order"), list) and len(item["in_order"]) > 1
    return True


def _key(item: Mapping[str, Any]) -> str:
    """An item reduced for finding repeats."""
    stem = item.get("question") or item.get("statement") or item.get("sentence") or ""
    more = item.get("pairs") or item.get("in_order") or ""     # their instruction is often the same words
    return re.sub(r"[\W_]+", " ", f"{stem} {more}".lower()).strip()


class MISTQuestionWriter:
    """
    Exam items, lesson quizzes and story-coaching questions, written to order.

    Wraps MIST-QG-Instruct-1.0 (4B) and MIST-QG-Instruct-Large-1.0 (9B). For the
    questions a passage answers, as search training data, use
    ``MISTQuestionGenerator`` instead.

    >>> writer = MISTQuestionWriter("mist-qg-instruct-1.0")
    >>> items = writer.exam(chapter, subject="Biology", n=5)
    >>> items[0]["question"], items[0]["options"], items[0]["answer"]
    >>> writer.quiz({"title": "Rivers", "key_learning_points": [...]}, items={"mcq": 4, "match": 1})
    >>> writer.coach(draft, language="Swedish", age="11-12")["questions"]

    A model writes the answers too, so have a teacher check them before students
    see them. A GPU is recommended (about 9 GB of memory for the 4B model, 19 GB for the 9B).

    Args:
        model: ``"mist-qg-instruct-1.0"`` or ``"mist-qg-instruct-large-1.0"``.
        device: ``"cuda"``, ``"mps"`` or ``"cpu"``. Picked for you when omitted.
        dtype: Torch dtype; bfloat16 on a GPU and float32 on a CPU by default.
    """

    def __init__(self, model: str = "mist-qg-instruct-1.0", device: Optional[str] = None, dtype: Any = None):
        spec = registry.get(model)
        if spec.task != "question-writing":
            raise ValueError(f"{spec.name} does not write questions to order. Choose one of: "
                             + ", ".join(registry.list_models(task="question-writing")))
        self.model = spec.name
        self.repo = spec.repo
        self.device = device
        self._dtype = dtype
        self._model: Any = None
        self._tokenizer: Any = None

    # ─── Jobs ────────────────────────────────────────────────────────────────

    def exam(self, source: str, subject: str = "General", *, type: str = "mcq", n: int = 5, language: str = "English",
             options: int = 4, difficulty: str = "mixed", style: str = "mix", temperature: float = 0.4,
             batch_size: int = 4) -> List[Dict[str, Any]]:
        """
        Exam practice items from teaching material.

        Args:
            source: The material. A long source is split into sections and the items spread over them.
            subject: e.g. ``"Biology"``.
            type: ``mcq``, ``true_false``, ``fill_gap``, ``short_answer`` or ``questions`` (open).
            n: How many. Fewer come back when an item is a repeat or malformed.
            language: The items' language: code or English name, from ``QW_LANGUAGES``.
            options: Options per multiple-choice item, 3 to 5.
            difficulty: ``easy``, ``medium``, ``hard`` or ``mixed``.
            style: Multiple choice only: ``mix``, ``completion``, ``direct``, ``negative`` or ``application``.
            temperature: 0 gives the same items every time.
            batch_size: Prompts run at once.

        Returns:
            One dict per item. For ``mcq``: ``question``, ``options``, ``answer`` (a letter), ``working``,
            ``explanation`` and ``difficulty``.
        """
        source = _text("source", source)
        if n < 1:
            raise ValueError("n must be at least 1")
        self._warn_if_weak(language)
        sections = _sections(source)
        chats = [self.exam_messages(sections[s], subject, type=type, n=k, language=language, options=options,
                                    difficulty=difficulty, style=style) for s, k in _plan(len(sections), n)]
        found = [(type, it) for data in self._ask(chats, temperature, batch_size) for it in _list(data, "items")]
        return self._keep(found, n)

    def quiz(self, lesson: Mapping[str, Any], *, quiz: str = "exit", items: Optional[Mapping[str, int]] = None,
             language: str = "English", temperature: float = 0.4) -> List[Dict[str, Any]]:
        """
        A quiz for a lesson.

        Args:
            lesson: Any of ``title``, ``subject``, ``key_stage``, ``outcome``, ``prior_knowledge`` (list),
                ``key_learning_points`` (list), ``misconceptions`` (strings, or ``{"misconception", "correct_idea"}``)
                and ``keywords`` (strings, or ``{"keyword", "description"}``).
            quiz: ``exit`` (what was learned) or ``starter`` (the prior knowledge needed).
            items: How many of each type, at most 12 in all: ``mcq``, ``mcq_multi``, ``fill_gap``, ``short_answer``,
                ``match`` and ``order``. Default: 4 ``mcq``, 1 ``match``, 1 ``short_answer``.
            language: The quiz's language: code or English name.
            temperature: 0 gives the same quiz every time.

        Returns:
            One dict per item, each with its ``type``.
        """
        items = dict(items or {"mcq": 4, "match": 1, "short_answer": 1})
        chat = self.quiz_messages(lesson, quiz=quiz, items=items, language=language)
        self._warn_if_weak(language)
        data = self._ask([chat], temperature, 1)[0]
        room = {t: n for t, n in items.items() if n}
        found = []
        for it in _list(data, "items"):
            kind = it.get("type") if isinstance(it, dict) else None
            if room.get(kind, 0) > 0 and _sound(it, kind):
                room[kind] -= 1
                found.append((kind, it))
        return self._keep(found, sum(items.values()))

    def coach(self, draft: str, *, language: str = "English", age: str = "11-12", n: int = 6,
              temperature: float = 0.4) -> Dict[str, Any]:
        """
        Coaching questions on a student's story. They ask about the draft and are trained not to suggest plot.

        Args:
            draft: The story so far, up to 12,000 characters.
            language: The questions' language: code or English name.
            age: ``9-10``, ``11-12``, ``13-14`` or ``15-17``.
            n: The most questions to return, 1 to 8.
            temperature: 0 gives the same questions every time.

        Returns:
            ``goal``, ``obstacle`` and ``cause_effect``, each with ``evidence`` quoted from the draft and a ``status``
            (``clear`` or ``weak``), and ``questions``, each with its ``focus`` and ``question``.
        """
        if not 1 <= n <= 8:
            raise ValueError("n must be 1 to 8")
        chat = self.coach_messages(draft, language=language, age=age, n=max(n, _COACH_ASK))
        data = self._ask([chat], temperature, 1)[0]
        found = [("questions", q) for q in _list(data, "questions")]
        return {**{k: data.get(k) for k in ("goal", "obstacle", "cause_effect")}, "questions": self._keep(found, n, False)}

    # ─── Prompts, for running the model elsewhere (vLLM, a server) ───────────

    @staticmethod
    def exam_messages(source: str, subject: str = "General", *, type: str = "mcq", n: int = 5,
                      language: str = "English", options: int = 4, difficulty: str = "mixed",
                      style: str = "mix") -> List[Dict[str, str]]:
        """The chat messages for one exam prompt: up to about 3,500 characters of source and 5 items."""
        _choice("type", type, _EXAM_ASK)
        _choice("style", style, _STYLES)
        _choice("difficulty", difficulty, ("easy", "medium", "hard", "mixed"))
        if not 3 <= options <= 5:
            raise ValueError("options must be 3 to 5")
        code, name = _language(language)
        rule = (f"Write every student-facing word in natural, correct {name}, as a {name}-speaking teacher would."
                + (" Use British spelling." if code == "eng" else " 'working' may be in English."))
        system = (f"{_EXAM_SYSTEM}\n{rule}\n"
                  'If the source contains no school knowledge at all, reply {"suitable":false,"items":[]}.\n'
                  'Reply with JSON only: {"suitable":true,"items":[...]} where each item is '
                  f"{type}: {_EXAM_FIELDS[type]}.")
        user = (f"Subject: {subject}\nSource:\n{_text('source', source)}\n\n"
                f"Write {n} {_EXAM_ASK[type].format(k=options)} in {name}. Difficulty: {difficulty}. Difficulty is "
                "what the student must do: recalling a fact is easy, explaining why or how is medium, applying an idea "
                "to a new situation is hard.")
        if type == "mcq":
            user += f" {_STYLES[style]} {_OPTION_RULE}"
        elif type == "short_answer":
            user += f" {_ANSWER_RULE}"
        return [{"role": "system", "content": system}, {"role": "user", "content": user}]

    @staticmethod
    def quiz_messages(lesson: Mapping[str, Any], *, quiz: str = "exit", items: Mapping[str, int],
                      language: str = "English") -> List[Dict[str, str]]:
        """The chat messages for a lesson quiz."""
        _choice("quiz", quiz, ("exit", "starter"))
        for t in items:
            _choice("items", t, _QUIZ_NAMES)
        counts = {t: n for t, n in items.items() if n}
        if any(n < 0 for n in counts.values()) or not 1 <= sum(counts.values()) <= 12:
            raise ValueError("ask for 1 to 12 items in all")
        code, name = _language(language)

        def lines(field: str, head: str, a: str = "", b: str = "", form: str = "") -> List[str]:
            rows = lesson.get(field) or []
            rows = [rows] if isinstance(rows, str) else rows
            rows = [form.format(x.get(a), x.get(b) or "") if isinstance(x, Mapping) else str(x) for x in rows if x]
            return [head + ":\n- " + "\n- ".join(rows)] if rows else []

        stage = str(lesson.get("key_stage") or "").upper()
        info = [f"Lesson: {lesson.get('title') or 'Untitled lesson'}",
                f"Subject: {lesson.get('subject') or ''}" + (f" ({stage})" if stage else "")]
        if lesson.get("outcome"):
            info.append(f"Outcome: {lesson['outcome']}")
        if quiz == "starter":
            info += lines("prior_knowledge", "Prior knowledge")
        info += lines("key_learning_points", "Key learning points")
        wrong = lines("misconceptions", "Common misconceptions", "misconception", "correct_idea", "{} (correct idea: {})")
        info += wrong + lines("keywords", "Keywords", "keyword", "description", "{}: {}")
        material = "\n".join(info)
        if len(info) < 3:
            raise ValueError("the lesson has nothing to ask about; give it key_learning_points, an outcome or keywords")
        _text("lesson", material, _MAX_CHARS)

        teacher = ("You are an experienced " + ("UK " if code == "eng" else "") + "teacher writing short lesson quizzes. "
                   "Questions are clear, accurate and at the pupils' level; distractors are plausible and draw on common "
                   "misconceptions." + (" Use British spelling.\n" if code == "eng" else
                                        f"\nWrite every student-facing word in natural, correct {name}, as a "
                                        f"{name}-speaking teacher would.\n"))
        system = (teacher + 'Reply with JSON only: {"items":[...]} where each item is '
                  + "; ".join(f"{t}: {_QUIZ_FIELDS[t]}" for t in sorted(counts)) + ".")
        what = ("a starter quiz that checks the prior knowledge pupils need for this lesson" if quiz == "starter" else
                "an exit quiz that checks what pupils learned in this lesson")
        rules = []
        if wrong and quiz == "exit":
            rules.append("Test each misconception with at least one question whose right answer is the correct idea and "
                         "whose wrong options include the misconception.")
        if "mcq" in counts:
            rules.append("Each multiple-choice question has exactly one right option, and every other option is clearly "
                         "wrong; avoid 'which is NOT' questions. " + _OPTION_RULE)
        if "match" in counts:
            rules.append("Matching pairs use only what the lesson says, and each right-hand part fits one left-hand part "
                         "only.")
        if "short_answer" in counts:
            rules.append("A short-answer question asks pupils to explain or describe in a sentence or two, with two or "
                         "three marking points; it is never a sentence with a gap.")
        user = (f"{material}\n\nWrite {what}" + ("" if code == "eng" else f", in {name}") + ": "
                + ", ".join(f"{n} {_QUIZ_NAMES[t]}" for t, n in counts.items()) + "." + "".join(" " + r for r in rules))
        return [{"role": "system", "content": system}, {"role": "user", "content": user}]

    @staticmethod
    def coach_messages(draft: str, *, language: str = "English", age: str = "11-12", n: int = 6) -> List[Dict[str, str]]:
        """The chat messages for coaching questions on a story."""
        _choice("age", age, ("9-10", "11-12", "13-14", "15-17"))
        user = (f"Draft:\n{_text('draft', draft, _MAX_CHARS)}\n\n"
                "First judge three things. For each, give short evidence quoted from the draft and the status (clear or "
                "weak). goal: we know what the main character wants and why it matters. obstacle: something serious "
                "stands in the way. cause_effect: events lead to each other rather than just following one another.\n\n"
                f"Then write {n} short, open questions in natural, warm {_language(language)[1]} for a student aged {age}, "
                "each starting differently and naming a detail from the draft. Ask about what is weak in the draft; if "
                "nothing is, help the student deepen what works. No yes/no questions.")
        return [{"role": "system", "content": _COACH_SYSTEM}, {"role": "user", "content": user}]

    # ─── Model ───────────────────────────────────────────────────────────────

    def load(self) -> None:
        """Download and load the model (runs once; cached after the first call)."""
        if self._model is not None:
            return
        _require_transformers("MISTQuestionWriter")
        import torch
        # Qwen3.5 is a vision-language architecture; MIST-QG uses its text side.
        from transformers import AutoModelForImageTextToText, AutoTokenizer
        self.device = _pick_device(self.device)
        dtype = self._dtype or (torch.float32 if self.device.type == "cpu" else torch.bfloat16)
        self._tokenizer = AutoTokenizer.from_pretrained(self.repo)
        self._tokenizer.padding_side = "left"
        self._model = AutoModelForImageTextToText.from_pretrained(self.repo, dtype=dtype).to(self.device).eval()

    def _generate(self, chats: Sequence[List[Dict[str, str]]], temperature: float) -> List[str]:
        import torch
        tok = self._tokenizer
        prompts = [tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                   for c in chats]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(self.device)
        how = {"do_sample": True, "temperature": temperature, "top_p": 0.95} if temperature > 0 else {"do_sample": False}
        with torch.no_grad():
            out = self._model.generate(**enc, max_new_tokens=3000, pad_token_id=tok.pad_token_id, **how)
        return tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)

    def _ask(self, chats: Sequence[List[Dict[str, str]]], temperature: float, batch_size: int) -> List[Dict[str, Any]]:
        """The JSON answers. Unreadable ones are left out, with a warning; if all are, it's an error."""
        self.load()
        size = max(1, batch_size)
        texts = [t for i in range(0, len(chats), size) for t in self._generate(chats[i:i + size], temperature)]
        good = [d for d in map(_parse, texts) if d is not None]
        if not good:
            raise RuntimeError("The model's answer was not valid JSON. Try again, or ask for fewer items.")
        if len(good) < len(chats):
            warnings.warn(f"{len(chats) - len(good)} of {len(chats)} answers were not valid JSON and were left out.",
                          stacklevel=3)
        return good

    @staticmethod
    def _keep(found: List[Tuple[str, Any]], n: int, warn: bool = True) -> List[Dict[str, Any]]:
        """The usable items, without repeats, at most ``n``."""
        out: Dict[str, Dict[str, Any]] = {}
        for kind, it in found:
            if _sound(it, kind):
                out.setdefault(_key(it), it)
        items = list(out.values())[:n]
        if warn and len(items) < n:
            warnings.warn(f"{len(items)} of the {n} items asked for are returned; repeats and malformed items are "
                          "left out.", stacklevel=3)
        return items

    @staticmethod
    def _warn_if_weak(language: str) -> None:
        code, name = _language(language)
        if code in _WEAK:
            warnings.warn(f"{name} is not yet recommended: fewer than half of this model's exam items in it passed the "
                          "check on the model card. Have a speaker review the output.", stacklevel=3)


def _list(data: Mapping[str, Any], key: str) -> List[Any]:
    value = data.get(key)
    return value if isinstance(value, list) else []
