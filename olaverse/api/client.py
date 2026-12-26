"""
Client for the hosted Olaverse API (https://docs.olaverselab.com).

    >>> from olaverse import Client
    >>> client = Client()                      # reads OLAVERSE_API_KEY
    >>> client.diacritize("se eranko naa si gbo o?", language="yor")
    'ṣé ẹranko náà sì gbọ́ o?'
    >>> client.detect_language(["Bawo ni?", "Kedu?"])   # one batched request
    [LanguageResult(language='yor', ...), LanguageResult(language='ibo', ...)]

Every task method takes one input or a list. Lists are split into the API's
batch sizes and the batches are sent concurrently, results in input order.
Transient failures (429, 502, 503, 504, dropped connections) are retried with
backoff; everything else raises a specific :class:`~olaverse.api.errors.APIError`.
"""

from __future__ import annotations

import base64
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, TypeVar, Union

from olaverse import registry
from olaverse.api.errors import (
    APIConnectionError, APIError, AuthenticationError, BatchError, error_for_status,
)
from olaverse.api.types import Decision, Extraction, LanguageResult, Questions

__all__ = ["Client", "DEFAULT_BASE_URL"]

DEFAULT_BASE_URL = "https://api.olaverselab.com"

# Batch item limits, from the API reference.
_BATCH_DIACRITIZE = 64
_BATCH_LANGUAGE_ID = 256
_BATCH_QUESTIONS = 64
_BATCH_QUESTIONS_CHARS = 200_000
_BATCH_EXTRACT = 16
_BATCH_DECIDE = 32

# 429 and 502 are documented as retryable; 503/504 come from load balancers in
# front of the API and are retried by the docs' own SmartRateLimit example.
_RETRY_STATUSES = frozenset({429, 502, 503, 504})

T = TypeVar("T")


class Client:
    """Olaverse API client.

    Args:
        api_key: API key from https://console.olaverselab.com. Defaults to the
            ``OLAVERSE_API_KEY`` environment variable, then ``OLAVERSE_KEY``.
        base_url: Defaults to ``OLAVERSE_URL`` or ``https://api.olaverselab.com``.
            A trailing ``/v1`` is accepted.
        timeout: Seconds per HTTP request. The docs recommend about 2 minutes.
        max_retries: Retries after the first attempt for retryable failures.
        max_retry_delay: Upper bound on any single wait, including a server's
            ``Retry-After`` (the gateway sends 900 for a one-minute window).
        max_concurrency: Batches in flight at once when a list spans several
            batches. Each batch counts as one request against the 600/minute
            account limit.
        session: A ``requests.Session`` to use, e.g. one with a proxy set.
    """

    def __init__(self, api_key: Optional[str] = None, *, base_url: Optional[str] = None,
                 timeout: float = 120.0, max_retries: int = 3, max_retry_delay: float = 60.0,
                 max_concurrency: int = 4, session: Any = None):
        self.api_key = api_key or os.environ.get("OLAVERSE_API_KEY") or os.environ.get("OLAVERSE_KEY")
        base = (base_url or os.environ.get("OLAVERSE_URL") or DEFAULT_BASE_URL).rstrip("/")
        if base.endswith("/v1"):
            base = base[: -len("/v1")]
        self.base_url = base
        self.timeout = timeout
        self.max_retries = max(0, int(max_retries))
        self.max_retry_delay = max_retry_delay
        self.max_concurrency = max(1, int(max_concurrency))
        if session is None:
            import requests
            session = requests.Session()
        self._session = session
        self._sleep = time.sleep

    # ── lifecycle ────────────────────────────────────────────────────────────

    def close(self) -> None:
        self._session.close()

    def __enter__(self) -> "Client":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __repr__(self) -> str:
        key = "set" if self.api_key else "missing"
        return f"Client(base_url={self.base_url!r}, api_key={key})"

    # ── account-free endpoints ───────────────────────────────────────────────

    def models(self) -> List[Dict[str, Any]]:
        """Models the API serves right now (``GET /v1/models``, no key needed)."""
        resp = self._request("GET", "/v1/models", auth=False)
        if isinstance(resp, dict) and isinstance(resp.get("data"), list):
            return resp["data"]
        return resp

    def health(self) -> Dict[str, Any]:
        """``GET /health``, no key needed."""
        return self._request("GET", "/health", auth=False)

    # ── diacritics ───────────────────────────────────────────────────────────

    def diacritize(self, text: Union[str, Sequence[str]], *, model: Optional[str] = None,
                   language: Union[str, Sequence[str], None] = None,
                   case_endings: Optional[bool] = None,
                   hints: Union[Mapping[str, str], Sequence[Optional[Mapping[str, str]]], None] = None,
                   aligned: Optional[bool] = None,
                   min_confidence: Optional[float] = None) -> Union[str, List[str]]:
        """Restore diacritics, tone marks and Arabic vowel marks.

        Args:
            text: One text (up to 10,000 characters) or a list of texts.
            model: ``"diacnet-2.0"`` (server default), ``"diacnet-mini-2.0"`` or
                ``"diactag-2.0"``.
            language: ``"yor"``, ``"ibo"``, ``"hau"``, ``"vie"``, ``"pol"``,
                ``"tur"``, ``"por"``, ``"spa"``, ``"fra"``, ``"ita"``, ``"ara"``,
                ``"ara-nocase"``, a 2-letter code, or ``"auto"`` (default). For a
                list of texts, one code for all or a list with one per text.
            case_endings: Arabic only. ``False`` leaves word endings unvowelled.
            hints: diacnet only. ``{"word": "meaning"}`` for words whose marks
                depend on meaning; for a list of texts, a list of these (or ``None``).
            aligned: diacnet only. ``True`` (default) keeps your letters and takes
                only the marks; ``False`` returns raw output, which may fix typos.
            min_confidence: diactag only. Characters below this are left as typed.

        Returns:
            The restored text, or a list in input order.
        """
        opts = _drop_none(model=self._model(model, "diacritics"), case_endings=case_endings,
                          aligned=aligned, min_confidence=min_confidence)
        if isinstance(text, str):
            if hints is not None and not isinstance(hints, Mapping):
                raise TypeError("hints must be a dict for a single text")
            if language is not None and not isinstance(language, str):
                raise TypeError("language must be a string for a single text")
            body = {"text": text, **opts, **_drop_none(language=language, hints=hints)}
            return self._request("POST", "/v1/diacritize", body)["text"]

        texts = list(text)
        per_lang = _per_item(language, len(texts), "language", scalar=str)
        per_hint = _per_item(hints, len(texts), "hints", scalar=Mapping)

        def send(idx: List[int]) -> List[Any]:
            body = {"texts": [texts[i] for i in idx], **opts}
            if per_lang is not None:
                body["language"] = [per_lang[i] for i in idx] if isinstance(per_lang, list) else per_lang
            if per_hint is not None:
                body["hints"] = [per_hint[i] for i in idx] if isinstance(per_hint, list) else [per_hint] * len(idx)
            items = self._request("POST", "/v1/diacritize/batch", body)
            items = items.get("texts", items.get("results")) if isinstance(items, dict) else items
            return [_item(it, lambda d: d["text"] if isinstance(d, dict) else d) for it in items]

        return self._batched(range(len(texts)), _BATCH_DIACRITIZE, send)

    # ── language identification ──────────────────────────────────────────────

    def detect_language(self, text: Union[str, Sequence[str]], *, model: Optional[str] = None,
                        mode: Optional[str] = None, top_k: Optional[int] = None,
                        ) -> Union[LanguageResult, List[LanguageResult]]:
        """Identify the language of a text (608 languages).

        Args:
            text: One text (up to 1,000 characters) or a list of texts.
            model: ``"lid-neural-608"`` (server default, most accurate) or
                ``"lid-lite-608"`` (fastest).
            mode: ``"traffic"`` (default; user input, chat, routing) or
                ``"coverage"`` (treats every language equally, for corpora).
            top_k: Runner-up languages to return in ``top``, 1 to 25 (default 3).
        """
        opts = _drop_none(model=self._model(model, "language-id"), mode=mode, top_k=top_k)
        if isinstance(text, str):
            resp = self._request("POST", "/v1/language-id", {"text": text, **opts})
            return LanguageResult.from_response(resp)

        texts = list(text)

        def send(idx: List[int]) -> List[Any]:
            resp = self._request("POST", "/v1/language-id/batch",
                                 {"texts": [texts[i] for i in idx], **opts})
            model_id = resp.get("model") if isinstance(resp, dict) else None
            items = resp.get("results", []) if isinstance(resp, dict) else resp
            return [_item(it, lambda d: LanguageResult.from_response(d, model_id)) for it in items]

        return self._batched(range(len(texts)), _BATCH_LANGUAGE_ID, send)

    # ── question generation ──────────────────────────────────────────────────

    def generate_questions(self, passage: Union[str, Sequence[str]], *,
                           n: Union[int, str, None] = None, language: Optional[str] = None,
                           question_language: Optional[str] = None, model: Optional[str] = None,
                           ) -> Union[Questions, List[Questions]]:
        """Write the questions a passage answers.

        Args:
            passage: One passage (up to 100,000 characters; long ones are
                chunked server-side) or a list of passages.
            n: Questions per passage, 1 to 100 (at most 5 per 2,000 characters),
                or ``"auto"``. Server default 3.
            language: The passage's language (``"yor"``, ``"yo"`` or
                ``"Yoruba"``). Detected if omitted.
            question_language: Language to write the questions in. Defaults to
                the passage's. Any passage can go to English or French; English
                or French can go to 30 supported languages.
            model: ``"mist-qg-1.1"``, the only hosted question model.
        """
        opts = _drop_none(n=n, language=language, question_language=question_language,
                          model=self._model(model, "question-generation"))
        if isinstance(passage, str):
            resp = self._request("POST", "/v1/questions/generate", {"passage": passage, **opts})
            return Questions(questions=list(resp.get("questions", [])),
                             language=resp.get("language"),
                             question_language=resp.get("question_language"),
                             warnings=list(resp.get("warnings") or []),
                             model=resp.get("model"), raw=resp)

        passages = list(passage)

        def send(idx: List[int]) -> List[Any]:
            resp = self._request("POST", "/v1/questions/generate/batch",
                                 {"passages": [passages[i] for i in idx], **opts})
            langs = resp.get("languages") or [None] * len(idx)
            qlangs = resp.get("question_languages") or [None] * len(idx)
            out = []
            for j, it in enumerate(resp.get("results", [])):
                out.append(_item(it, lambda qs, j=j: Questions(
                    questions=list(qs["questions"] if isinstance(qs, dict) else qs),
                    language=langs[j], question_language=qlangs[j],
                    model=resp.get("model"), raw=qs if isinstance(qs, dict) else {"questions": qs})))
            return out

        return self._batched(range(len(passages)), _BATCH_QUESTIONS, send,
                             max_chars=_BATCH_QUESTIONS_CHARS, size_of=lambda i: len(passages[i]))

    # ── questions to order ───────────────────────────────────────────────────

    def write_exam(self, source: str, subject: str = "General", **options: Any) -> Dict[str, Any]:
        """Exam practice items from teaching material, with the answers checked against it.

        Args:
            source: The material, up to 200,000 characters. Long ones are split into sections.
            subject: e.g. ``"Biology"``.
            **options: ``type`` (``mcq``, ``true_false``, ``fill_gap``, ``short_answer``, ``questions``), ``n`` (up to
                50), ``language``, ``options``, ``difficulty``, ``style``, ``revision_passage``, ``check``, ``working``.

        Returns:
            The response: ``items``, ``warnings``, ``usage`` and, unless ``check=False``, the ``check`` report.
        """
        return self._request("POST", "/v1/questions/exam", {"source": source, "subject": subject, **options})

    def write_quiz(self, lesson: Mapping[str, Any], *, items: Optional[Mapping[str, int]] = None,
                   **options: Any) -> Dict[str, Any]:
        """A starter or exit quiz for a lesson, with the answers checked against it.

        Args:
            lesson: ``title``, ``subject``, ``key_stage``, ``outcome``, ``prior_knowledge``, ``key_learning_points``,
                ``misconceptions`` and ``keywords``; see ``MISTQuestionWriter.quiz``.
            items: How many of each type, e.g. ``{"mcq": 4, "match": 1}``.
            **options: ``quiz`` (``exit`` or ``starter``), ``language``, ``check``, ``explanations``.

        Returns:
            The response: ``items``, ``warnings``, ``usage`` and ``check``.
        """
        return self._request("POST", "/v1/questions/quiz", {"lesson": dict(lesson), **_drop_none(items=items), **options})

    def coach_story(self, draft: str, **options: Any) -> Dict[str, Any]:
        """Coaching questions on a student's story draft.

        Args:
            draft: The story so far, up to 12,000 characters.
            **options: ``language``, ``age``, ``n``, ``diagnosis``, and ``bank`` (``True``, or a list of your own
                questions to choose from).

        Returns:
            The response: ``questions``, ``warnings``, ``usage`` and, unless ``diagnosis=False``, what the draft
            does well and what is weak.
        """
        return self._request("POST", "/v1/questions/coach", {"draft": draft, **options})

    # ── extraction ───────────────────────────────────────────────────────────

    def extract(self, text: Optional[str] = None, *, template: Union[Mapping[str, Any], str],
                image: Union[bytes, str, os.PathLike, None] = None,
                instructions: Optional[str] = None, model: Optional[str] = None) -> Extraction:
        """Turn one document into JSON shaped like ``template``.

        Args:
            text: Document text (up to 120,000 characters).
            template: JSON template, e.g. ``{"total": "number", "date": "date",
                "items": [{"name": "string", "price": "number"}]}``. Leaf types:
                ``verbatim-string``, ``string``, ``number``, ``integer``, ``date``,
                ``date-time``, ``boolean``, ``["a", "b"]`` (pick one),
                ``[["a", "b"]]`` (pick any).
            image: A JPEG/PNG photo or scan as bytes, a file path, base64 or a
                data URL (up to 10 MB). Give text, image or both.
            instructions: e.g. ``"Dates are day/month/year"``.
            model: ``"mist-extract-1.0"`` (server default).

        Returns:
            :class:`Extraction`. Check ``.ok``: a document the model could not
            turn into valid JSON comes back with ``data=None`` and ``error`` set.
        """
        if text is None and image is None:
            raise ValueError("give text, image or both")
        body = _drop_none(template=template, text=text, image=_encode_image(image),
                          instructions=instructions, model=self._model(model, "extraction"))
        return Extraction.from_response(self._request("POST", "/v1/extract", body))

    def extract_many(self, documents: Sequence[Union[str, Mapping[str, Any]]], *,
                     template: Union[Mapping[str, Any], str, None] = None,
                     instructions: Optional[str] = None,
                     model: Optional[str] = None) -> List[Extraction]:
        """Extract several documents, batched 16 per request.

        Args:
            documents: Each is document text, or a dict with ``text`` and/or
                ``image`` and optionally its own ``template``.
            template: Template for every document that does not carry its own.
        """
        model_id = self._model(model, "extraction")
        docs: List[Dict[str, Any]] = []
        for i, d in enumerate(documents):
            doc = {"text": d} if isinstance(d, str) else dict(d)
            if "image" in doc:
                doc["image"] = _encode_image(doc["image"])
            doc.setdefault("template", template)
            if doc["template"] is None:
                raise ValueError(f"document {i} has no template and no shared template was given")
            if instructions is not None:
                doc.setdefault("instructions", instructions)
            doc["id"] = str(i)
            docs.append(_drop_none(**doc))

        def send(idx: List[int]) -> List[Any]:
            resp = self._request("POST", "/v1/extract/batch",
                                 _drop_none(model=model_id, documents=[docs[i] for i in idx]))
            by_id = {str(r.get("id")): r for r in resp.get("results", [])}
            out = []
            for i in idx:
                r = by_id.get(str(i))
                if r is None:
                    out.append(APIError(f"no result returned for document {i}"))
                elif r.get("status") and r.get("data") is None and r.get("error"):
                    out.append(error_for_status(int(r["status"]), r))
                else:
                    out.append(Extraction.from_response(r, resp.get("model")))
            return out

        return self._batched(range(len(docs)), _BATCH_EXTRACT, send)

    # ── decisions ────────────────────────────────────────────────────────────

    def decide(self, state: Any = None, *, questions: Mapping[str, Mapping[str, Any]],
               images: Optional[Sequence[Union[bytes, str, os.PathLike]]] = None,
               model: Optional[str] = None) -> Decision:
        """Answer typed questions about a state with calibrated probabilities.

        Args:
            state: A message, ticket, record or transcript: string, dict or
                list, up to 65,536 tokens. Required unless ``images`` is given.
            questions: 1 to 64 questions keyed by your own IDs. Each has a
                ``type`` (``choice``, ``noul`` or ``score``), ``instructions``,
                and ``criteria``: for ``choice`` a dict of option key ->
                description, for ``score`` a list of levels lowest first, for
                ``noul`` optional ``{"true": ..., "false": ...}`` descriptions.
                e.g. ``{"team": {"type": "choice", "instructions": "Which team?",
                "criteria": {"billing": "payments", "tech": None}},
                "refund": {"type": "noul", "instructions": "Asks for money back."}}``.
            images: Up to 16 images (bytes, paths, base64 or data URLs).
            model: ``"purplemist-mini-2.0"`` (server default).
        """
        if state is None and not images:
            raise ValueError("give a state, images or both")
        body = _drop_none(state=state, questions=dict(questions),
                          images=[_encode_image(im) for im in images] if images else None,
                          model=self._model(model, "decisions"))
        resp = self._request("POST", "/v1/decide", body)
        return Decision(answers=resp.get("answers", {}), model=resp.get("model"), raw=resp)

    def decide_many(self, states: Sequence[Any], *, questions: Mapping[str, Mapping[str, Any]],
                    model: Optional[str] = None) -> List[Decision]:
        """Ask the same questions about many states, batched 32 per request."""
        model_id = self._model(model, "decisions")
        cases = [{"id": str(i), "state": s, "questions": dict(questions)} for i, s in enumerate(states)]

        def send(idx: List[int]) -> List[Any]:
            resp = self._request("POST", "/v1/decide/batch",
                                 _drop_none(model=model_id, cases=[cases[i] for i in idx]))
            by_id = {str(r.get("id")): r for r in resp.get("results", [])}
            out = []
            for i in idx:
                r = by_id.get(str(i))
                if r is None:
                    out.append(APIError(f"no result returned for case {i}"))
                elif "error" in r:
                    out.append(error_for_status(int(r.get("status") or 500), r))
                else:
                    answers = r.get("answers", {k: v for k, v in r.items() if k != "id"})
                    out.append(Decision(answers=answers, model=resp.get("model"), raw=r))
            return out

        return self._batched(range(len(cases)), _BATCH_DECIDE, send)

    # ── internals ────────────────────────────────────────────────────────────

    def _model(self, name: Optional[str], task: str) -> Optional[str]:
        """Map a registry name to its hosted ID, failing early on local-only models.

        Names the registry does not know are passed through unchanged, so a model
        released after this version of the library still works.
        """
        if name is None:
            return None
        try:
            spec = registry.get(name)
        except ValueError:
            return name
        if spec.task != task:
            raise ValueError(f"{spec.name!r} is a {spec.task} model, not {task}")
        if spec.hosted is None:
            served = ", ".join(registry.list_models(task, hosted=True)) or "none"
            raise ValueError(
                f"{spec.name!r} is not served by the Olaverse API. Hosted {task} models: {served}"
            )
        return spec.hosted

    def _request(self, method: str, path: str, body: Any = None, *, auth: bool = True) -> Any:
        if auth and not self.api_key:
            raise AuthenticationError(
                "No API key. Pass Client(api_key=...) or set OLAVERSE_API_KEY. "
                "Create a key at https://console.olaverselab.com."
            )
        import requests

        headers = {"Accept": "application/json"}
        if auth:
            headers["Authorization"] = f"Bearer {self.api_key}"
        url = self.base_url + path

        for attempt in range(self.max_retries + 1):
            last = attempt == self.max_retries
            try:
                resp = self._session.request(method, url, json=body, headers=headers,
                                             timeout=self.timeout)
            except requests.exceptions.ConnectionError as e:
                # Never reached the server (includes ConnectTimeout), so resending
                # cannot double-bill.
                if last:
                    raise APIConnectionError(f"{method} {path}: {e}") from e
                self._sleep(self._backoff(attempt, None))
                continue
            except requests.exceptions.RequestException as e:
                # Includes ReadTimeout: the request may have run and been billed,
                # so it is not resent.
                raise APIConnectionError(f"{method} {path}: {e}") from e

            if 200 <= resp.status_code < 300:
                try:
                    return resp.json()
                except ValueError as e:
                    raise APIError(f"invalid JSON in {resp.status_code} response",
                                   status=resp.status_code, body=resp.text) from e

            if resp.status_code in _RETRY_STATUSES and not last:
                self._sleep(self._backoff(attempt, resp.headers.get("Retry-After")))
                continue

            try:
                parsed = resp.json()
            except ValueError:
                parsed = resp.text
            raise error_for_status(resp.status_code, parsed)

        raise AssertionError("unreachable")  # pragma: no cover

    def _backoff(self, attempt: int, retry_after: Optional[str]) -> float:
        if retry_after is not None:
            try:
                return min(float(retry_after), self.max_retry_delay)
            except ValueError:
                pass
        delay = (2 ** attempt) * (1 + random.uniform(0, 0.1))
        return min(delay, self.max_retry_delay)

    def _batched(self, indices, size: int, send: Callable[[List[int]], List[Any]], *,
                 max_chars: Optional[int] = None,
                 size_of: Optional[Callable[[int], int]] = None) -> List[Any]:
        """Split ``indices`` into batches, send them concurrently, keep input order.

        ``send`` returns one entry per index: a result, or an :class:`APIError`
        for an item that failed on its own. Any failed item raises
        :class:`BatchError` carrying the successful results alongside.
        """
        chunks = _chunk(list(indices), size, max_chars, size_of)
        if not chunks:
            return []
        if len(chunks) == 1 or self.max_concurrency == 1:
            parts = [send(c) for c in chunks]
        else:
            with ThreadPoolExecutor(max_workers=min(self.max_concurrency, len(chunks))) as pool:
                parts = list(pool.map(send, chunks))

        results: List[Any] = []
        for chunk, part in zip(chunks, parts):
            if len(part) != len(chunk):
                raise APIError(f"batch returned {len(part)} results for {len(chunk)} inputs")
            results.extend(part)
        errors = [(i, r) for i, r in enumerate(results) if isinstance(r, APIError)]
        if errors:
            raise BatchError(results, errors)
        return results


# ── helpers ──────────────────────────────────────────────────────────────────

def _drop_none(**kw) -> Dict[str, Any]:
    return {k: v for k, v in kw.items() if v is not None}


def _chunk(items: List[T], size: int, max_chars: Optional[int],
           size_of: Optional[Callable[[T], int]]) -> List[List[T]]:
    chunks: List[List[T]] = []
    cur: List[T] = []
    chars = 0
    for it in items:
        n = size_of(it) if size_of else 0
        if cur and (len(cur) >= size or (max_chars and chars + n > max_chars)):
            chunks.append(cur)
            cur, chars = [], 0
        cur.append(it)
        chars += n
    if cur:
        chunks.append(cur)
    return chunks


def _per_item(value, n: int, name: str, scalar):
    """Validate a per-item option: one value for all, or a list of length n."""
    if value is None or isinstance(value, scalar):
        return value
    value = list(value)
    if len(value) != n:
        raise ValueError(f"{name} has {len(value)} entries for {n} texts")
    return value


def _item(it: Any, build: Callable[[Any], T]) -> Union[T, APIError]:
    """Turn one batch item into a result, or an APIError if the item failed."""
    if isinstance(it, dict) and "error" in it and not it.get("data"):
        err = it["error"]
        status = it.get("status") or (err.get("code") if isinstance(err, dict) else None) or 500
        return error_for_status(int(status), it)
    return build(it)


def _encode_image(image: Union[bytes, str, os.PathLike, None]) -> Optional[str]:
    """Bytes or a file path become base64; base64 and data URLs pass through."""
    if image is None:
        return None
    if isinstance(image, (bytes, bytearray)):
        return base64.b64encode(bytes(image)).decode("ascii")
    if isinstance(image, os.PathLike) or (
            isinstance(image, str) and not image.startswith("data:")
            and len(image) < 4096 and os.path.isfile(image)):
        with open(image, "rb") as f:
            return base64.b64encode(f.read()).decode("ascii")
    if isinstance(image, str) and image.startswith(("http://", "https://")):
        raise ValueError("the API does not fetch image links; pass bytes, a file path or base64")
    return image
