"""Tests for olaverse.api.Client against a scripted fake HTTP session."""
import base64
import threading

import pytest
import requests

from olaverse.api import (
    APIConnectionError, AuthenticationError, BadRequest, BatchError, Client, Decision,
    Extraction, InsufficientCredit, LanguageResult, Questions, RateLimited, ServerError,
    ValidationError,
)


class FakeResponse:
    def __init__(self, status=200, body=None, headers=None, text=None):
        self.status_code = status
        self._body = body
        self.headers = headers or {}
        self.text = text if text is not None else ("" if body is None else str(body))

    def json(self):
        if self._body is None:
            raise ValueError("no JSON")
        return self._body


class FakeSession:
    """Answers each request with the next scripted response, or via a handler."""

    def __init__(self, *responses, handler=None):
        self.responses = list(responses)
        self.handler = handler
        self.calls = []
        self.lock = threading.Lock()
        self.closed = False

    def request(self, method, url, json=None, headers=None, timeout=None):
        with self.lock:
            self.calls.append({"method": method, "url": url, "json": json,
                               "headers": headers, "timeout": timeout})
            if self.handler:
                return self.handler(method, url, json)
            r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r

    def close(self):
        self.closed = True


def make(*responses, handler=None, **kw):
    session = FakeSession(*responses, handler=handler)
    client = Client(api_key="sk-test", session=session, **kw)
    client._sleep = lambda s: client.__dict__.setdefault("slept", []).append(s)
    return client, session


# ─── configuration ───────────────────────────────────────────────────────────

def test_key_and_url_from_environment(monkeypatch):
    monkeypatch.delenv("OLAVERSE_API_KEY", raising=False)
    monkeypatch.setenv("OLAVERSE_KEY", "sk-docs-name")
    monkeypatch.setenv("OLAVERSE_URL", "https://staging.example/v1/")
    c = Client(session=FakeSession())
    assert c.api_key == "sk-docs-name"
    assert c.base_url == "https://staging.example"
    monkeypatch.setenv("OLAVERSE_API_KEY", "sk-preferred")
    assert Client(session=FakeSession()).api_key == "sk-preferred"


def test_missing_key_fails_before_any_request(monkeypatch):
    monkeypatch.delenv("OLAVERSE_API_KEY", raising=False)
    monkeypatch.delenv("OLAVERSE_KEY", raising=False)
    session = FakeSession()
    with pytest.raises(AuthenticationError, match="OLAVERSE_API_KEY"):
        Client(session=session).diacritize("x")
    assert session.calls == []


def test_repr_hides_key():
    c, _ = make()
    assert "sk-test" not in repr(c)


def test_models_needs_no_key(monkeypatch):
    monkeypatch.delenv("OLAVERSE_API_KEY", raising=False)
    monkeypatch.delenv("OLAVERSE_KEY", raising=False)
    session = FakeSession(FakeResponse(200, {"data": [{"id": "diacnet-2.0"}]}))
    assert Client(session=session).models() == [{"id": "diacnet-2.0"}]
    assert "Authorization" not in session.calls[0]["headers"]
    assert session.calls[0]["url"] == "https://api.olaverselab.com/v1/models"


def test_context_manager_closes_session():
    c, s = make()
    with c:
        pass
    assert s.closed


# ─── model resolution ────────────────────────────────────────────────────────

def test_registry_names_map_to_hosted_ids():
    c, s = make(FakeResponse(200, {"text": "ọ"}))
    c.diacritize("o", model="olaverse/DiacTag-2.0")
    assert s.calls[0]["json"]["model"] == "diactag-2.0"


def test_local_only_model_rejected_before_request():
    c, s = make()
    with pytest.raises(ValueError, match="not served by the Olaverse API.*diacnet-2.0"):
        c.diacritize("o", model="diactag-1.0")
    assert s.calls == []


def test_wrong_task_model_rejected():
    c, _ = make()
    with pytest.raises(ValueError, match="language-id model, not diacritics"):
        c.diacritize("o", model="lid-lite-608")


def test_unknown_model_passes_through_for_future_releases():
    c, s = make(FakeResponse(200, {"text": "ọ"}))
    c.diacritize("o", model="diacnet-3.0")
    assert s.calls[0]["json"]["model"] == "diacnet-3.0"


def test_model_omitted_lets_server_default():
    c, s = make(FakeResponse(200, {"text": "ọ"}))
    c.diacritize("o")
    assert "model" not in s.calls[0]["json"]


# ─── diacritize ──────────────────────────────────────────────────────────────

def test_diacritize_single():
    c, s = make(FakeResponse(200, {"text": "ṣé", "model": "diacnet-2.0", "language": "yor"}))
    assert c.diacritize("se", language="yor", hints={"se": "do"}, aligned=True) == "ṣé"
    call = s.calls[0]
    assert call["method"] == "POST"
    assert call["url"].endswith("/v1/diacritize")
    assert call["json"] == {"text": "se", "language": "yor", "hints": {"se": "do"}, "aligned": True}
    assert call["headers"]["Authorization"] == "Bearer sk-test"
    assert call["timeout"] == 120.0


def test_diacritize_list_splits_into_batches_of_64_in_order():
    def handler(method, url, body):
        assert url.endswith("/v1/diacritize/batch")
        return FakeResponse(200, {"texts": [t.upper() for t in body["texts"]]})

    c, s = make(handler=handler)
    texts = [f"t{i}" for i in range(150)]
    assert c.diacritize(texts) == [t.upper() for t in texts]
    assert sorted(len(call["json"]["texts"]) for call in s.calls) == [22, 64, 64]


def test_diacritize_per_text_language_and_hints_are_sliced_per_batch():
    def handler(method, url, body):
        n = len(body["texts"])
        assert len(body["language"]) == n and len(body["hints"]) == n
        assert all(l == f"l{t[1:]}" for t, l in zip(body["texts"], body["language"]))
        return FakeResponse(200, {"texts": body["texts"]})

    c, _ = make(handler=handler)
    texts = [f"t{i}" for i in range(70)]
    c.diacritize(texts, language=[f"l{i}" for i in range(70)], hints=[None] * 70)


def test_diacritize_mismatched_language_list():
    c, _ = make()
    with pytest.raises(ValueError, match="language has 1 entries for 2 texts"):
        c.diacritize(["a", "b"], language=["yor"])


def test_diacritize_accepts_object_items():
    c, _ = make(FakeResponse(200, {"texts": [{"text": "ọ"}, "ẹ"]}))
    assert c.diacritize(["o", "e"]) == ["ọ", "ẹ"]


# ─── language-id ─────────────────────────────────────────────────────────────

LID = {"language": "yor", "script": "Latn", "label": "yor_Latn", "language_name": "Yoruba",
       "confidence": 0.98, "top": [{"label": "yor_Latn", "score": 0.98}], "warnings": [],
       "model": "lid-neural-608", "mode": "traffic", "usage": {"texts": 1}}


def test_detect_language_single():
    c, s = make(FakeResponse(200, LID))
    r = c.detect_language("Bawo ni?", model="lid-lite-608", top_k=5)
    assert isinstance(r, LanguageResult)
    assert (r.language, r.label, r.name, r.confidence) == ("yor", "yor_Latn", "Yoruba", 0.98)
    assert r.raw["mode"] == "traffic"
    assert s.calls[0]["json"] == {"text": "Bawo ni?", "model": "lid-lite-608", "top_k": 5}


def test_detect_language_batches_of_256():
    def handler(method, url, body):
        return FakeResponse(200, {"results": [dict(LID, language=t) for t in body["texts"]]})

    c, s = make(handler=handler)
    out = c.detect_language([str(i) for i in range(300)])
    assert [r.language for r in out] == [str(i) for i in range(300)]
    assert len(s.calls) == 2


# ─── questions ───────────────────────────────────────────────────────────────

def test_generate_questions_single():
    c, s = make(FakeResponse(200, {"questions": ["a?", "b?"], "language": "yor",
                                   "question_language": "eng", "model": "mist-qg-1.1",
                                   "warnings": []}))
    q = c.generate_questions("passage", n=2, question_language="en")
    assert isinstance(q, Questions) and list(q) == ["a?", "b?"] and len(q) == 2
    assert q.question_language == "eng"
    assert s.calls[0]["json"] == {"passage": "passage", "n": 2, "question_language": "en"}


def test_generate_questions_batch_respects_200k_character_cap():
    def handler(method, url, body):
        n = len(body["passages"])
        assert sum(map(len, body["passages"])) <= 200_000
        return FakeResponse(200, {"results": [["q?"]] * n, "languages": ["eng"] * n,
                                  "question_languages": ["eng"] * n})

    c, s = make(handler=handler)
    out = c.generate_questions(["x" * 90_000] * 5)
    assert len(out) == 5 and all(list(q) == ["q?"] for q in out)
    assert len(s.calls) == 3  # 2 + 2 + 1 passages


def test_mist_qg_1_5b_is_local_only():
    c, _ = make()
    with pytest.raises(ValueError, match="mist-qg-1.1"):
        c.generate_questions("p", model="mist-qg-1.5b")


def test_questions_to_order():
    c, s = make(handler=lambda method, url, body: FakeResponse(200, {"items": []}))
    assert c.write_exam("Plants make sugar.", "Biology", n=3, type="true_false") == {"items": []}
    c.write_quiz({"title": "Rivers"}, items={"mcq": 2}, quiz="starter")
    c.write_quiz({"title": "Rivers"})
    c.coach_story("I ran home.", age="9-10", bank=True)
    assert [k["json"] for k in s.calls] == [
        {"source": "Plants make sugar.", "subject": "Biology", "n": 3, "type": "true_false"},
        {"lesson": {"title": "Rivers"}, "items": {"mcq": 2}, "quiz": "starter"}, {"lesson": {"title": "Rivers"}},
        {"draft": "I ran home.", "age": "9-10", "bank": True}]


# ─── extraction ──────────────────────────────────────────────────────────────

def test_extract_with_image_bytes_and_path(tmp_path):
    png = b"\x89PNG fake"
    path = tmp_path / "r.png"
    path.write_bytes(png)
    resp = {"model": "mist-extract-1.0", "data": {"total": 4500},
            "confidence": {"total": 0.97}, "usage": {}}
    c, s = make(FakeResponse(200, resp), FakeResponse(200, resp))
    r = c.extract(template={"total": "number"}, image=png)
    assert r.ok and r["total"] == 4500 and r.confidence["total"] == 0.97
    assert s.calls[0]["json"]["image"] == base64.b64encode(png).decode()
    c.extract("text", template={"total": "number"}, image=str(path))
    assert s.calls[1]["json"]["image"] == base64.b64encode(png).decode()


def test_extract_invalid_json_is_not_an_exception():
    c, _ = make(FakeResponse(200, {"data": None, "error": "model output was not valid JSON",
                                   "raw": "{oops"}))
    r = c.extract("t", template={"a": "string"})
    assert not r.ok and "not valid JSON" in r.error
    with pytest.raises(KeyError, match="extraction failed"):
        r["a"]


def test_extract_rejects_image_links():
    c, _ = make()
    with pytest.raises(ValueError, match="does not fetch image links"):
        c.extract(template={"a": "string"}, image="https://example.com/r.png")


def test_extract_many_partial_failure_raises_batch_error_with_results():
    def handler(method, url, body):
        results = []
        for d in body["documents"]:
            if d["text"] == "bad":
                results.append({"id": d["id"], "data": None, "confidence": None,
                                "error": "empty document", "status": 400})
            else:
                results.append({"id": d["id"], "data": {"a": d["text"]}, "confidence": {"a": 1}})
        return FakeResponse(200, {"model": "mist-extract-1.0", "results": results[::-1]})

    c, s = make(handler=handler)
    with pytest.raises(BatchError) as ei:
        c.extract_many(["x", "bad", "y"], template={"a": "string"})
    err = ei.value
    assert [i for i, _ in err.errors] == [1]
    assert isinstance(err.errors[0][1], BadRequest)
    assert err.results[0]["a"] == "x" and err.results[2]["a"] == "y"
    assert s.calls[0]["json"]["documents"][0]["template"] == {"a": "string"}


def test_extract_many_batches_of_16():
    def handler(method, url, body):
        return FakeResponse(200, {"results": [{"id": d["id"], "data": {}, "confidence": {}}
                                              for d in body["documents"]]})

    c, s = make(handler=handler)
    assert len(c.extract_many(["d"] * 40, template={})) == 40
    assert sorted(len(x["json"]["documents"]) for x in s.calls) == [8, 16, 16]


# ─── decisions ───────────────────────────────────────────────────────────────

QUESTIONS = {"refund": {"type": "noul"}}


def test_decide_single():
    c, s = make(FakeResponse(200, {"model": "purplemist-mini-2.0",
                                   "answers": {"refund": {"type": "noul", "noul": 0.97}}}))
    d = c.decide("I want my money back", questions=QUESTIONS)
    assert isinstance(d, Decision) and d["refund"]["noul"] == 0.97
    assert s.calls[0]["json"] == {"state": "I want my money back", "questions": QUESTIONS}


def test_decide_many():
    def handler(method, url, body):
        assert url.endswith("/v1/decide/batch")
        return FakeResponse(200, {"results": [{"id": case["id"], "answers": {"refund": {"noul": 0.5}}}
                                              for case in body["cases"]]})

    c, s = make(handler=handler)
    out = c.decide_many(["a"] * 40, questions=QUESTIONS)
    assert len(out) == 40 and out[39]["refund"]["noul"] == 0.5
    assert len(s.calls) == 2


def test_decide_requires_state_or_images():
    c, _ = make()
    with pytest.raises(ValueError):
        c.decide(questions=QUESTIONS)


# ─── errors and retries ──────────────────────────────────────────────────────

@pytest.mark.parametrize("status,exc", [
    (400, BadRequest), (401, AuthenticationError), (402, InsufficientCredit),
    (403, AuthenticationError), (422, ValidationError),
])
def test_error_status_mapping_is_not_retried(status, exc):
    body = {"error": {"code": status, "message": "nope"}, "detail": "full detail"}
    c, s = make(FakeResponse(status, body))
    with pytest.raises(exc) as ei:
        c.diacritize("x")
    assert ei.value.status == status
    assert ei.value.message == "nope" and ei.value.detail == "full detail"
    assert len(s.calls) == 1


def test_429_retries_and_caps_retry_after():
    gateway = {"success": False, "message": "Rate limit exceeded"}
    c, s = make(FakeResponse(429, gateway, headers={"Retry-After": "900"}),
                FakeResponse(200, {"text": "ọ"}))
    assert c.diacritize("o") == "ọ"
    assert c.slept == [60.0]
    assert len(s.calls) == 2


def test_502_retries_with_exponential_backoff_then_raises():
    c, s = make(*[FakeResponse(502, {"error": {"code": 502, "message": "model failed"}})] * 4)
    with pytest.raises(ServerError, match="model failed"):
        c.diacritize("o")
    assert len(s.calls) == 4  # 1 + 3 retries
    assert [round(x) for x in c.slept] == [1, 2, 4]


def test_429_after_retries_raises_rate_limited():
    c, _ = make(*[FakeResponse(429, {"message": "Rate limit exceeded"})] * 2, max_retries=1)
    with pytest.raises(RateLimited, match="Rate limit exceeded"):
        c.diacritize("o")


def test_connection_error_retried_but_read_timeout_is_not():
    c, s = make(requests.exceptions.ConnectionError("reset"), FakeResponse(200, {"text": "ọ"}))
    assert c.diacritize("o") == "ọ"

    c, s = make(requests.exceptions.ReadTimeout("slow"), FakeResponse(200, {"text": "ọ"}))
    with pytest.raises(APIConnectionError, match="slow"):
        c.diacritize("o")
    assert len(s.calls) == 1


def test_non_json_error_body():
    c, _ = make(FakeResponse(500, None, text="<html>Bad gateway</html>"), max_retries=0)
    with pytest.raises(ServerError, match="Bad gateway"):
        c.diacritize("o")


def test_top_level_exports():
    import olaverse
    assert olaverse.Client is Client
    assert issubclass(olaverse.APIError, Exception)
