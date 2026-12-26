"""MISTQuestionWriter: prompts, splitting, parsing and clean-up, with the model itself faked."""
import json

import pytest

from olaverse import MISTQuestionWriter
from olaverse.llm import question_writer as mod

MCQ = {"question": "What do leaves take in?", "options": ["Oxygen", "Carbon dioxide", "Helium", "Neon"], "answer": "B",
       "working": "w", "explanation": "e", "difficulty": "easy"}
LESSON = {"title": "Rivers", "subject": "Geography", "key_stage": "ks3", "outcome": "I can explain erosion.",
          "prior_knowledge": ["Water flows downhill"], "key_learning_points": ["Rivers erode their banks"],
          "misconceptions": [{"misconception": "Rivers never move", "correct_idea": "They change course"}],
          "keywords": [{"keyword": "Erosion", "description": "Wearing away"}]}


@pytest.fixture
def writer(monkeypatch):
    w = MISTQuestionWriter()
    w.prompts, w.answers = [], []
    monkeypatch.setattr(w, "load", lambda: None)

    def generate(chats, temperature):
        w.prompts += chats
        return [w.answers.pop(0) for _ in chats]
    monkeypatch.setattr(w, "_generate", generate)
    return w


def mcqs(*stems, **more):
    return json.dumps({"suitable": True, "items": [{**MCQ, "question": s, **more} for s in stems]})


def test_choosing_a_model():
    assert MISTQuestionWriter().repo == "olaverse/MIST-QG-Instruct-1.0"
    assert MISTQuestionWriter("olaverse/MIST-QG-Instruct-Large-1.0").model == "mist-qg-instruct-large-1.0"
    with pytest.raises(ValueError, match="to order"):
        MISTQuestionWriter("mist-qg-1.1")


def test_exam_prompt():
    system, user = MISTQuestionWriter.exam_messages("Plants make sugar.", "Biology", n=3, language="fr", options=3)
    assert "natural, correct French" in system["content"] and "British" not in system["content"]
    assert 'each item is mcq: {"question","working","options"' in system["content"]
    assert user["content"].startswith("Subject: Biology\nSource:\nPlants make sugar.\n\nWrite 3 multiple-choice questions "
                                      "with exactly 3 options and ONE correct answer in French. Difficulty: mixed.")
    assert "British" in MISTQuestionWriter.exam_messages("x", type="true_false")[0]["content"]


@pytest.mark.parametrize("kwargs,match", [({"type": "essay"}, "type"), ({"style": "odd"}, "style"), ({"options": 9}, "options"),
                                          ({"language": "Klingon"}, "Unsupported"), ({"difficulty": "x"}, "difficulty")])
def test_exam_mistakes_are_explained(kwargs, match):
    with pytest.raises(ValueError, match=match):
        MISTQuestionWriter.exam_messages("source", **kwargs)


def test_quiz_prompt():
    system, user = MISTQuestionWriter.quiz_messages(LESSON, items={"short_answer": 1, "mcq": 2, "match": 0})
    assert "UK teacher" in system["content"] and system["content"].index("mcq:") < system["content"].index("short_answer:")
    text = user["content"]
    assert text.startswith("Lesson: Rivers\nSubject: Geography (KS3)\nOutcome: I can explain erosion.\nKey learning points:\n- ")
    assert "- Rivers never move (correct idea: They change course)" in text and "- Erosion: Wearing away" in text
    assert "Write an exit quiz that checks what pupils learned in this lesson: 1 short answer, 2 multiple choice." in text
    assert "Prior knowledge" not in text and "Matching" not in text
    starter = MISTQuestionWriter.quiz_messages(LESSON, quiz="starter", items={"mcq": 1}, language="swe")
    assert "Prior knowledge:\n- Water flows downhill" in starter[1]["content"] and ", in Swedish: 1" in starter[1]["content"]
    for bad, match in (({"items": {"mcq": 13}}, "1 to 12"), ({"items": {"essay": 1}}, "items"),
                       ({"items": {"mcq": 1}, "quiz": "mid"}, "quiz")):
        with pytest.raises(ValueError, match=match):
            MISTQuestionWriter.quiz_messages(LESSON, **bad)
    with pytest.raises(ValueError, match="nothing to ask"):
        MISTQuestionWriter.quiz_messages({"title": "Rivers"}, items={"mcq": 1})


def test_long_source_is_split_and_items_spread(writer):
    source = "\n\n".join(f"Paragraph {i}. " + "Plants need light. " * 90 for i in range(4))     # ~1,700 characters each
    assert all(len(s) <= 3500 for s in mod._sections(source)) and len(mod._sections(source)) == 2
    writer.answers = [mcqs(*(f"Prompt {p}, question {i}?" for i in range(k))) for p, k in enumerate((4, 3, 3, 3))]
    assert len(writer.exam(source, "Biology", n=13)) == 13
    assert [c[1]["content"].split("Write ")[1].split()[0] for c in writer.prompts] == ["4", "3", "3", "3"]
    assert "Paragraph 0" in writer.prompts[0][1]["content"] and "Paragraph 3" in writer.prompts[3][1]["content"]
    assert mod._plan(5, 2) == [(0, 1), (4, 1)] and mod._plan(5, 1) == [(2, 1)]


def test_no_text_is_lost_when_splitting():
    text = "word " * 3000 + "\n\n" + "Short one.\n\n" * 5
    assert "".join("".join(mod._sections(text)).split()) == "".join(text.split())


def test_repeats_and_broken_items_are_left_out(writer):
    items = [MCQ, {**MCQ, "question": "what do leaves take in"}, {**MCQ, "question": "No key?", "answer": "F"},
             {**MCQ, "question": "Two the same?", "options": ["a", "a"]}, "text", {**MCQ, "question": "Other?"}]
    writer.answers = [json.dumps({"items": items})]
    with pytest.warns(UserWarning, match="2 of the 5"):
        assert [i["question"] for i in writer.exam("source", n=5)] == [MCQ["question"], "Other?"]


def test_unreadable_answers(writer):
    writer.answers = ['Sure! {"items": [' + json.dumps(MCQ) + "]} done", '{"items": [']
    with pytest.warns(UserWarning) as seen:
        assert len(writer.exam("source", n=6)) == 1
    assert "1 of 2 answers" in str(seen[0].message)
    writer.answers = ["no idea"]
    with pytest.raises(RuntimeError, match="valid JSON"):
        writer.exam("source", n=1)


def test_weak_languages_warn(writer):
    writer.answers = [mcqs("Ìbéèrè?")]
    with pytest.warns(UserWarning, match="Yoruba is not yet recommended"):
        writer.exam("source", n=1, language="yo")


def test_quiz_keeps_to_the_mix(writer):
    match = {"type": "match", "question": "Match them.", "pairs": [["a", "b"], ["c", "d"]]}
    writer.answers = [json.dumps({"items": [{"type": "mcq", **MCQ}, {"type": "mcq", **MCQ, "question": "Extra?"}, match]})]
    assert [i["type"] for i in writer.quiz(LESSON, items={"mcq": 1, "match": 1})] == ["mcq", "match"]


def test_coach(writer):
    ask = lambda q: {"focus": "goal", "question": q}                                           # noqa: E731
    area = {"evidence": "I ran", "status": "weak"}
    writer.answers = [json.dumps({"goal": area, "obstacle": area, "cause_effect": area,
                                  "questions": [ask("Why did you run?"), ask("Why did you run?"), ask("Who?"), ask("Where?")]})]
    out = writer.coach("I ran home.", language="Swedish", age="9-10", n=2)
    assert out["goal"]["status"] == "weak" and [q["question"] for q in out["questions"]] == ["Why did you run?", "Who?"]
    assert "Then write 6 short, open questions in natural, warm Swedish for a student aged 9-10" in writer.prompts[0][1]["content"]
    for bad in ({"draft": " "}, {"draft": "x", "age": "30"}, {"draft": "x", "n": 0}, {"draft": "x" * 12_001}):
        with pytest.raises(ValueError):
            writer.coach(**bad)
