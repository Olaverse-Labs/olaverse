"""Olaverse speech (experimental)."""
from typing import TYPE_CHECKING

from olaverse._lazy import attach as _attach

_EXPORTS = {
    "BaseAcousticModel": ".base",
    "BaseVocoder": ".base",
    "ExperimentalWarning": ".base",
    "TTSPipeline": ".pipeline",
}

_SUBMODULES = ('base', 'pipeline')

__all__ = list(_EXPORTS)
__getattr__, __dir__ = _attach(__name__, _EXPORTS, _SUBMODULES)

if TYPE_CHECKING:  # pragma: no cover — for IDEs and type checkers only
    from olaverse.speech.base import BaseAcousticModel, BaseVocoder, ExperimentalWarning
    from olaverse.speech.pipeline import TTSPipeline
