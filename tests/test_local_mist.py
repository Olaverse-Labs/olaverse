"""Unit tests for the local PurpleMIST, MIST-Extract and MIST-QG 1.x wrappers.

The vendored model code is replaced with fakes, so these need no downloads.
Real-model checks live in tests/test_integration.py.
"""
import contextlib
import sys
import types
from unittest.mock import MagicMock, patch

import pytest

from olaverse.api.types import Decision, Extraction
from olaverse.llm import MISTExtract, MISTQuestionGenerator, PurpleMIST


@contextlib.contextmanager
def _fake_module(name, **attrs):
    """Stand in for one module. Unlike patch.dict(sys.modules), this leaves every
    other module imported meanwhile (torch, which cannot be imported twice) alone."""
    mod = types.ModuleType(name)
    mod.__dict__.update(attrs)
    missing = object()
    saved = sys.modules.get(name, missing)
    sys.modules[name] = mod
    try:
        yield mod
    finally:
        if saved is missing:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = saved


@pytest.fixture
def no_torch_checks():
    with patch("olaverse.llm.purplemist._require_transformers"), \
         patch("olaverse.llm.extract._require_transformers"), \
         patch("olaverse.llm.purplemist._pick_device", return_value="cpu"), \
         patch("olaverse.llm.extract._pick_device", return_value="cpu"):
        yield


# ─── PurpleMIST ──────────────────────────────────────────────────────────────

QUESTIONS = {
    "team": {"type": "choice", "instructions": "Which team?",
             "criteria": {"billing": "payments", "tech": None}},
    "refund": {"type": "noul", "instructions": "Asks for money back."},
}


def test_purplemist_resolves_registry_names():
    pm = PurpleMIST("olaverse/PurpleMIST-Mini-1.0")
    assert pm.model == "purplemist-mini-1.0"
    assert pm.repo == "olaverse/PurpleMIST-Mini-1.0"
    assert PurpleMIST().model == "purplemist-mini-2.0"


def test_purplemist_rejects_other_tasks_and_unknown_models():
    with pytest.raises(ValueError, match="extraction model, not decisions"):
        PurpleMIST("mist-extract-1.0")
    with pytest.raises(ValueError, match="Unknown model"):
        PurpleMIST("purplemist-9")


def test_purplemist_decide_delegates_and_wraps(no_torch_checks):
    decider = MagicMock()
    decider.decide.return_value = {"refund": {"type": "noul", "noul": 0.97}}
    Decider = MagicMock()
    Decider.from_pretrained.return_value = decider
    with _fake_module("olaverse.llm._purplemist.purplemist", Decider=Decider):
        pm = PurpleMIST("purplemist-mini-2.0", dtype="float32", max_len=4096)
        d = pm.decide({"message": "refund me"}, questions=QUESTIONS)
        d2 = pm.decide(questions=QUESTIONS, images=[b"png"])

    assert isinstance(d, Decision) and d["refund"]["noul"] == 0.97
    assert d.model == "purplemist-mini-2.0"
    Decider.from_pretrained.assert_called_once()           # loaded once, reused
    _, kw = Decider.from_pretrained.call_args
    assert Decider.from_pretrained.call_args[0][0] == "olaverse/PurpleMIST-Mini-2.0"
    assert kw["max_len"] == 4096 and kw["device"] == "cpu"
    assert str(kw["dtype"]) == "torch.float32"
    first, second = decider.decide.call_args_list
    assert first.args[0] == {"message": "refund me"} and first.kwargs["image"] is None
    assert second.args[0] == "" and second.kwargs["image"] == [b"png"]
    assert isinstance(d2, Decision)


def test_purplemist_validates_input_before_loading():
    pm = PurpleMIST()
    with pytest.raises(ValueError, match="state, images or both"):
        pm.decide(questions=QUESTIONS)
    with pytest.raises(ValueError, match="questions is empty"):
        pm.decide("x", questions={})
    assert pm._decider is None


# ─── MIST-Extract ────────────────────────────────────────────────────────────

def _fake_extractor(results_for):
    ex = MagicMock()
    ex.extract_batch.side_effect = lambda docs, max_new_tokens: [results_for(d) for d in docs]
    Extractor = MagicMock()
    Extractor.from_pretrained.return_value = ex
    return Extractor, ex


def test_extract_single_and_dtype_default(no_torch_checks):
    Extractor, ex = _fake_extractor(lambda d: {"data": {"total": 4500}, "confidence": {"total": 0.97}})
    with _fake_module("olaverse.llm._mist_extract.mist_extract", Extractor=Extractor):
        x = MISTExtract("mist-extract-flash-1.0")
        r = x.extract("Total: 4,500", template={"total": "number"}, instructions="amounts in naira")

    assert isinstance(r, Extraction) and r.ok and r["total"] == 4500
    assert r.confidence["total"] == 0.97 and r.model == "mist-extract-flash-1.0"
    args, kw = Extractor.from_pretrained.call_args
    assert args[0] == "olaverse/MIST-Extract-Flash-1.0"
    assert str(kw["dtype"]) == "torch.float32"              # CPU default
    doc = ex.extract_batch.call_args.args[0][0]
    assert doc == {"text": "Total: 4,500", "image": None, "template": {"total": "number"},
                   "instructions": "amounts in naira"}


def test_extract_invalid_json_is_reported_not_raised(no_torch_checks):
    Extractor, _ = _fake_extractor(lambda d: {"data": None, "confidence": None, "raw": "{oops",
                                              "error": "output is not valid JSON"})
    with _fake_module("olaverse.llm._mist_extract.mist_extract", Extractor=Extractor):
        r = MISTExtract().extract("x", template={"a": "string"})
    assert not r.ok and r.error == "output is not valid JSON" and r.raw["raw"] == "{oops"


def test_extract_many_batches_and_per_document_templates(no_torch_checks):
    Extractor, ex = _fake_extractor(lambda d: {"data": {"t": d["template"]}, "confidence": {}})
    docs = ["a", {"text": "b", "template": {"own": "string"}}, {"image": b"img"}, "d", "e"]
    with _fake_module("olaverse.llm._mist_extract.mist_extract", Extractor=Extractor):
        out = MISTExtract().extract_many(docs, template={"shared": "string"}, batch_size=2)
    assert [r.data["t"] for r in out] == [{"shared": "string"}, {"own": "string"},
                                          {"shared": "string"}, {"shared": "string"},
                                          {"shared": "string"}]
    assert [len(c.args[0]) for c in ex.extract_batch.call_args_list] == [2, 2, 1]


def test_extract_many_validates_documents():
    x = MISTExtract()
    with pytest.raises(ValueError, match="no template"):
        x.extract_many(["a"])
    with pytest.raises(ValueError, match="text, image or both"):
        x.extract_many([{"text": ""}], template={})
    assert x._extractor is None


# ─── MIST-QG 1.x ─────────────────────────────────────────────────────────────

def test_qg_model_selection():
    assert MISTQuestionGenerator().plain is False                     # 1.5b default unchanged
    qg = MISTQuestionGenerator("olaverse/MIST-QG-1.1")
    assert qg.plain and qg.model_name == "olaverse/MIST-QG-1.1" and qg.size == "mist-qg-1.1"
    assert MISTQuestionGenerator("mist-qg-1.0").model_name == "olaverse/MIST-QG-1.0"


def test_qg_prompt_matches_model_card():
    p = MISTQuestionGenerator.build_prompt("The Nile is long.", "yo", "en", n=2)
    assert p == ("Passage (Yoruba):\nThe Nile is long.\n\n"
                 "2 questions in English that this passage answers, in your own words:\n")
    assert MISTQuestionGenerator.build_prompt("x", "English", n=1).startswith(
        "Passage (English):\nx\n\n1 question in English")
    auto = MISTQuestionGenerator.build_prompt("x", "Wolof", "French", n="auto")
    assert auto.endswith("Questions in French that this passage answers, in your own words:\n")
    assert "Passage (Wolof)" in auto                                  # unknown names pass through


def test_qg_parse_stops_at_blank_line():
    text = "- What is the Nile?\n- How long is it?\n\n- ignored\n"
    assert MISTQuestionGenerator._parse_plain(text) == ["What is the Nile?", "How long is it?"]
    assert MISTQuestionGenerator._parse_plain("no list here") == []


def test_qg_chunks_respect_limit_and_keep_text():
    passage = " ".join(f"word{i}" for i in range(1000))
    chunks = MISTQuestionGenerator._chunks(passage, size=500)
    assert all(len(c) <= 500 for c in chunks)
    assert " ".join(chunks) == passage


def test_qg_1_5b_rejects_1x_options():
    qg = MISTQuestionGenerator()
    with pytest.raises(ValueError, match="MIST-QG 1.x"):
        qg.generate("passage text here", n=None)


def test_qg_plain_generation_spreads_n_over_chunks_and_dedupes():
    torch = pytest.importorskip("torch")

    class Enc(dict):
        def to(self, device):
            return self

    prompts_seen = []

    class Tok:
        pad_token_id = 0

        def __call__(self, prompts, return_tensors, padding):
            prompts_seen.extend(prompts)
            return Enc(input_ids=torch.zeros((len(prompts), 3), dtype=torch.long))

        def decode(self, ids, skip_special_tokens):
            return "- Same question?\n- Same question?\n- Other?\n\n"

    model = MagicMock()
    model.generate.side_effect = lambda **kw: torch.zeros((kw["input_ids"].shape[0], 6), dtype=torch.long)

    qg = MISTQuestionGenerator("mist-qg-1.1")
    qg._loaded, qg._tokenizer, qg._model, qg.device = True, Tok(), model, "cpu"
    long_passage = " ".join(["word"] * 900)                             # ~4,500 chars -> 3 chunks
    out = qg.generate_batch([long_passage, "short passage"], n=7, language="eng", temperature=0)

    assert out == [["Same question?", "Other?"], ["Same question?", "Other?"]]
    asks = sorted(p.split("\n\n")[1].split(" in ")[0] for p in prompts_seen)
    assert asks == ["2 questions", "5 questions", "5 questions"]       # 5 + 2 for the long one, 5 cap
    assert model.generate.call_args.kwargs["do_sample"] is False
