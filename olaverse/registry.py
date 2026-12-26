"""
The Olaverse model registry: one entry per model, in one place.

Every model the library knows about is a :class:`ModelSpec` below. Adding a new
release is one ``_add(...)`` line; task modules look models up here instead of
hard-coding repo IDs, and the version lives in the key (``"diacnet-2.0"``), never
in a class name.

``local`` says whether this version of the library can run the model on your
machine. ``hosted`` is the model's ID on the Olaverse API
(https://api.olaverselab.com), or ``None`` if the API does not serve it.

    >>> from olaverse import list_models, model_info
    >>> list_models(task="diacritics")
    ['diacnet-yor-viterbi', 'diacnet-yor-db', ...]
    >>> model_info("olaverse/DiacNet-2.0").hosted
    'diacnet-2.0'
"""

from __future__ import annotations

import difflib
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Dict, List, Mapping, Optional

__all__ = ["ModelSpec", "TASKS", "get", "list_models", "model_info", "resolve_name"]

TASKS = (
    "diacritics",
    "language-id",
    "question-generation",
    "question-writing",
    "title-generation",
    "extraction",
    "decisions",
    "embeddings",
    "reranking",
    "encoder",
    "tokenizer",
    "chat",
    "vision",
    "text-to-speech",
)


@dataclass(frozen=True)
class ModelSpec:
    """Everything the library needs to know about one model."""

    name: str
    """Canonical registry key, lowercase, e.g. ``"diacnet-2.0"``."""
    repo: str
    """Hugging Face repo ID, e.g. ``"olaverse/diacnet-2.0"``."""
    task: str
    """One of :data:`TASKS`."""
    family: str
    """Model family, e.g. ``"diacnet"``, ``"diactag"``, ``"lid-lite"``."""
    local: bool = True
    """Runnable locally by this version of the library."""
    hosted: Optional[str] = None
    """Model ID on the Olaverse API, or ``None`` if not served there."""
    extra: Optional[str] = None
    """``pip install olaverse[<extra>]`` needed to run it locally, if any."""
    description: str = ""
    meta: Mapping[str, object] = field(default_factory=dict)
    """Family-specific settings (e.g. ``lang``/``method`` for diacritizers)."""

    @property
    def url(self) -> str:
        return f"https://huggingface.co/{self.repo}"


_REGISTRY: Dict[str, ModelSpec] = {}


def _add(name: str, task: str, family: str, *, repo: Optional[str] = None,
         local: bool = True, hosted: Optional[str] = None,
         extra: Optional[str] = None, description: str = "", **meta) -> None:
    key = name.lower()
    if key in _REGISTRY:
        raise ValueError(f"duplicate registry entry {key!r}")
    if task not in TASKS:
        raise ValueError(f"unknown task {task!r} for {key!r}")
    _REGISTRY[key] = ModelSpec(
        name=key,
        repo=repo or f"olaverse/{name}",
        task=task,
        family=family,
        local=local,
        hosted=hosted,
        extra=extra,
        description=description,
        meta=MappingProxyType(dict(meta)),
    )


# ─── Diacritics ──────────────────────────────────────────────────────────────
# Order matters: Diacritizer.MODEL_REGISTRY is built from these entries in order.
_add("diacnet-yor-viterbi", "diacritics", "diacnet-legacy", lang="yo", method="viterbi",
     description="Yorùbá tone restoration, statistical Viterbi decoder")
_add("diacnet-yor-db", "diacritics", "diacnet-legacy", lang="yo", method="knn",
     description="Yorùbá dot-below restoration, character k-NN")
_add("diacnet-ig", "diacritics", "diacnet-legacy", lang="ig", method="knn",
     description="Igbo dot-below restoration, character k-NN")
_add("diacnet-yor", "diacritics", "diacnet-legacy", lang="yo", method="bilstm",
     extra="deeplearning", description="Yorùbá tone restoration, BiLSTM")
_add("diacnet-yor-x", "diacritics", "diacnet-legacy", lang="yo", method="transformer",
     extra="deeplearning", description="Yorùbá tone restoration, AfriBERTa")
_add("diacnet-1.0", "diacritics", "diacnet", lang="multi", method="diacnet",
     extra="deeplearning", description="Multilingual ByT5 restorer, 10 languages")
_add("diacnet-1.1", "diacritics", "diacnet", lang="multi", method="diacnet",
     extra="deeplearning", description="diacnet-1.0 trained on a larger corpus")
_add("diactag-1.0", "diacritics", "diactag", lang="multi", method="diactag",
     extra="deeplearning", description="Per-character tagger, 10 languages, cannot corrupt text")
_add("diactag-2.0", "diacritics", "diactag", lang="multi", method="diactag",
     hosted="diactag-2.0", extra="deeplearning",
     description="37.9M per-character tagger, 11 languages incl. Arabic ([onnx] for int8)")
_add("diacnet-2.0", "diacritics", "diacnet", lang="multi", method="diacnet2",
     hosted="diacnet-2.0", extra="deeplearning",
     description="582M ByT5 restorer, 11 languages incl. Arabic, aligned output")
_add("diacnet-mini-2.0", "diacritics", "diacnet", lang="multi", method="diacnet2",
     hosted="diacnet-mini-2.0", extra="deeplearning",
     description="Smaller diacnet-2.0, 11 languages")

# ─── Language identification ─────────────────────────────────────────────────
_add("lid-lite-5", "language-id", "lid-lite",
     description="Zero-dependency LID: Yorùbá, Igbo, Hausa, Pidgin, English")
_add("lid-neural-5", "language-id", "lid-neural", extra="deeplearning",
     description="AfriBERTa LID, 5 Nigerian-context languages")
_add("lid-neural-5.1", "language-id", "lid-neural", extra="deeplearning",
     description="ModernBERT LID on mist-encoder-base-ng, 5 languages")
_add("lid-lite-25", "language-id", "lid-lite", extra="lid",
     description="fastText LID, 25 languages")
_add("lid-neural-25.1", "language-id", "lid-neural", extra="deeplearning",
     description="XLM-R LID, 25 languages, tuned on passages")
_add("lid-neural-25.2", "language-id", "lid-neural", extra="deeplearning",
     description="XLM-R LID, 25 languages, tuned on questions")
_add("lid-lite-608", "language-id", "lid-lite", hosted="lid-lite-608",
     extra="lid", description="fastText LID, 608 languages")
_add("lid-neural-608", "language-id", "lid-neural", hosted="lid-neural-608",
     extra="deeplearning", description="mmBERT LID, 608 languages")

# ─── Question & title generation ─────────────────────────────────────────────
_add("mist-qg-1.5b", "question-generation", "mist-qg", extra="deeplearning",
     description="Qwen2.5 question generator, 25+ languages (superseded by mist-qg-1.1)")
_add("mist-qg-1.0", "question-generation", "mist-qg", repo="olaverse/MIST-QG-1.0", extra="deeplearning", description="4B Qwen3.5 question generator, 324 languages")
_add("mist-qg-1.1", "question-generation", "mist-qg", repo="olaverse/MIST-QG-1.1", hosted="mist-qg-1.1", extra="deeplearning",
     description="Fine-tune of mist-qg-1.0 with controllable question count and language")
_add("mist-qg-1.1-gguf", "question-generation", "mist-qg", repo="olaverse/MIST-QG-1.1-GGUF",
     local=False, description="GGUF quantizations of mist-qg-1.1 for llama.cpp")
_add("mist-qg-instruct-1.0", "question-writing", "mist-qg", repo="olaverse/MIST-QG-Instruct-1.0",
     hosted="mist-qg-instruct-1.0", extra="deeplearning",
     description="4B: exam items, lesson quizzes and story-coaching questions to order, 34 languages")
_add("mist-qg-instruct-large-1.0", "question-writing", "mist-qg", repo="olaverse/MIST-QG-Instruct-Large-1.0",
     extra="deeplearning", description="9B version of mist-qg-instruct-1.0, more exam items pass the check")
_add("mist-tg-0.3b", "title-generation", "mist-tg", extra="deeplearning",
     description="300M ByT5 title generator")

# ─── Extraction & decisions ──────────────────────────────────────────────────
_add("mist-extract-1.0", "extraction", "mist-extract", repo="olaverse/MIST-Extract-1.0", hosted="mist-extract-1.0", extra="deeplearning",
     description="4B document-to-JSON extractor with per-field confidence")
_add("mist-extract-flash-1.0", "extraction", "mist-extract", repo="olaverse/MIST-Extract-Flash-1.0", extra="deeplearning", description="2B faster mist-extract-1.0")
_add("purplemist-flash-1.0", "decisions", "purplemist", repo="olaverse/PurpleMIST-Flash-1.0", extra="deeplearning", description="7.9B System One decision model")
_add("purplemist-mini-1.0", "decisions", "purplemist", repo="olaverse/PurpleMIST-Mini-1.0", extra="deeplearning", description="4B System One decision model")
_add("purplemist-mini-2.0", "decisions", "purplemist", repo="olaverse/PurpleMIST-Mini-2.0", hosted="purplemist-mini-2.0", extra="deeplearning",
     description="4B multimodal System One decision model, long context")

# ─── Retrieval & encoders ────────────────────────────────────────────────────
_add("naija-embed-base", "embeddings", "naija-embed", extra="retrieval",
     description="Cross-lingual sentence embeddings for Hausa, Yorùbá, Igbo")
_add("mist-reranker-150m", "reranking", "mist-reranker", extra="retrieval",
     description="ModernBERT cross-encoder reranker")
_add("mist-reranker-22.7m", "reranking", "mist-reranker", repo="olaverse/mist-reranker-22.7M",
     extra="retrieval", description="MiniLM cross-encoder reranker for CPU")
_add("mist-encoder-base-ng", "encoder", "mist-encoder", extra="deeplearning",
     description="ModernBERT masked-LM encoder for Nigerian languages")

# ─── Tokenizers ──────────────────────────────────────────────────────────────
_add("otk-bpe-50k", "tokenizer", "otk-bpe", description="50k BPE for Nigerian languages")
_add("otk-bpe", "tokenizer", "otk-bpe", description="Byte-level BPE: Swahili, Kinyarwanda, French, English")

# ─── Chat LLMs ───────────────────────────────────────────────────────────────
_add("mist-mini-8b", "chat", "mist", repo="olaverse/MIST-Mini-8B", extra="deeplearning",
     description="8B general chat model (Llama 3.1 merge)")
_add("mist-mini-8b-thinking", "chat", "mist", repo="olaverse/MIST-Mini-8B-Thinking", extra="deeplearning",
     description="MIST-Mini-8B trained to reason step by step in <think> tags")
_add("mist-1-70b", "chat", "mist", repo="olaverse/MIST-1-70B", extra="deeplearning",
     description="70B general chat model (Llama 3.1 merge)")
_add("mist-1-140b", "chat", "mist", repo="olaverse/MIST-1-140B", extra="deeplearning",
     description="140B general chat model (MIST-1-70B frankenmerge)")
_add("mist-1-140b-4bit", "chat", "mist", repo="olaverse/MIST-1-140B-4bit", extra="deeplearning",
     description="MIST-1-140B quantized to 4-bit (about 70 GB of GPU memory)")

# ─── Vision ──────────────────────────────────────────────────────────────────
_add("prism-upscaler-2x", "vision", "prism", extra="vision", description="2x image upscaler (FSRCNN)")
_add("prism-upscaler-4x", "vision", "prism", extra="vision", description="4x image upscaler (FSRCNN)")
_add("prism-upscaler-max", "vision", "prism", extra="vision", description="Upscale to any size (LIIF)")
_add("prism-denoiser", "vision", "prism", extra="vision", description="Removes noise, blur and JPEG artefacts (U-Net)")
_add("prism-steganography", "vision", "prism", extra="vision", description="Hides an 8-character message in an image")

# ─── Speech ──────────────────────────────────────────────────────────────────
_add("mist-tts-mini-1.0", "text-to-speech", "mist-tts", repo="olaverse/MIST-TTS-Mini-1.0", extra="tts",
     description="89M text to speech, 10 languages, 55 voices, runs on a CPU")


# ─── Lookup ──────────────────────────────────────────────────────────────────

def resolve_name(name: str) -> str:
    """Normalise ``"olaverse/DiacNet-2.0"`` and friends to a registry key."""
    key = name.strip().lower()
    if key.startswith("olaverse/"):
        key = key[len("olaverse/"):]
    return key


def get(name: str) -> ModelSpec:
    """Return the :class:`ModelSpec` for ``name``, case-insensitively.

    Raises:
        ValueError: if the model is unknown, with the closest matches.
    """
    key = resolve_name(name)
    spec = _REGISTRY.get(key)
    if spec is None:
        close = difflib.get_close_matches(key, _REGISTRY.keys(), n=3, cutoff=0.6)
        hint = f" Did you mean: {', '.join(close)}?" if close else ""
        raise ValueError(
            f"Unknown model {name!r}.{hint} "
            f"See olaverse.list_models() for everything available."
        )
    return spec


model_info = get


def list_models(task: Optional[str] = None, *, local: Optional[bool] = None,
                hosted: Optional[bool] = None, family: Optional[str] = None) -> List[str]:
    """List registry keys, optionally filtered.

    Args:
        task: Only models for this task (see :data:`TASKS`).
        local: ``True`` for models runnable locally by this version,
            ``False`` for ones that are not yet.
        hosted: ``True`` for models served by the Olaverse API.
        family: Only this family, e.g. ``"diactag"``.
    """
    if task is not None and task not in TASKS:
        raise ValueError(f"Unknown task {task!r}. Tasks: {', '.join(TASKS)}")
    out = []
    for spec in _REGISTRY.values():
        if task is not None and spec.task != task:
            continue
        if local is not None and spec.local != local:
            continue
        if hosted is not None and (spec.hosted is not None) != hosted:
            continue
        if family is not None and spec.family != family:
            continue
        out.append(spec.name)
    return out
