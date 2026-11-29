"""Result types returned by :class:`olaverse.api.Client`.

Each keeps the full response under ``raw`` so a field the API adds later is
never lost, and exposes the common fields as attributes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional


@dataclass(frozen=True)
class LanguageResult:
    """One language-identification answer.

    ``language`` is ISO 639-3 (``"yor"``); ``label`` adds the script
    (``"yor_Latn"``). ``"zxx_Zxxx"`` means no language was found.
    """

    language: str
    label: str
    script: Optional[str]
    name: Optional[str]
    confidence: float
    top: List[Dict[str, Any]] = field(default_factory=list)
    warnings: List[Any] = field(default_factory=list)
    model: Optional[str] = None
    raw: Dict[str, Any] = field(default_factory=dict, repr=False)

    @classmethod
    def from_response(cls, d: Dict[str, Any], model: Optional[str] = None) -> "LanguageResult":
        return cls(
            language=d.get("language"),
            label=d.get("label"),
            script=d.get("script"),
            name=d.get("language_name"),
            confidence=d.get("confidence"),
            top=list(d.get("top") or []),
            warnings=list(d.get("warnings") or []),
            model=d.get("model", model),
            raw=d,
        )


@dataclass(frozen=True)
class Questions:
    """Questions generated from one passage. Iterates over the question strings."""

    questions: List[str]
    language: Optional[str] = None
    question_language: Optional[str] = None
    warnings: List[Any] = field(default_factory=list)
    model: Optional[str] = None
    raw: Dict[str, Any] = field(default_factory=dict, repr=False)

    def __iter__(self) -> Iterator[str]:
        return iter(self.questions)

    def __len__(self) -> int:
        return len(self.questions)

    def __getitem__(self, i):
        return self.questions[i]


@dataclass(frozen=True)
class Extraction:
    """A document turned into template-shaped JSON.

    ``data`` mirrors the template; ``confidence`` has the same keys with
    calibrated probabilities. If the model's output was not valid JSON the API
    still answers 200 (and does not bill): ``data`` is ``None`` and ``error``
    says why. Check :attr:`ok` before reading ``data``.
    """

    data: Optional[Dict[str, Any]]
    confidence: Optional[Dict[str, Any]]
    model: Optional[str] = None
    error: Optional[str] = None
    raw: Dict[str, Any] = field(default_factory=dict, repr=False)

    @property
    def ok(self) -> bool:
        return self.data is not None

    def __getitem__(self, key):
        if self.data is None:
            raise KeyError(f"{key!r}: extraction failed ({self.error})")
        return self.data[key]

    @classmethod
    def from_response(cls, d: Dict[str, Any], model: Optional[str] = None) -> "Extraction":
        err = d.get("error")
        if isinstance(err, dict):
            err = err.get("message")
        return cls(data=d.get("data"), confidence=d.get("confidence"),
                   model=d.get("model", model), error=err, raw=d)


@dataclass(frozen=True)
class Decision:
    """Answers to typed questions about one state, keyed by your question IDs.

    Each answer is the API's dict, e.g. ``{"type": "choice", "choice": "billing",
    "probabilities": {...}, "confidence": 0.86}`` or ``{"type": "noul", "noul": 0.97}``.
    """

    answers: Dict[str, Dict[str, Any]]
    model: Optional[str] = None
    raw: Dict[str, Any] = field(default_factory=dict, repr=False)

    def __getitem__(self, key):
        return self.answers[key]

    def __iter__(self):
        return iter(self.answers)
