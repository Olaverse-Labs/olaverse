"""Olaverse LLMs: MIST chat, MIST task models, PurpleMIST and MIST-Extract."""
from typing import TYPE_CHECKING

from olaverse._lazy import attach as _attach

_EXPORTS = {
    "LIDNeural5": ".detector",
    "MIST": ".mist",
    "MISTTitleGenerator": ".mist_tasks",
    "MISTQuestionGenerator": ".mist_tasks",
    "QG_LANGUAGES": ".mist_tasks",
    "MISTQuestionWriter": ".question_writer",
    "QW_LANGUAGES": ".question_writer",
    "PurpleMIST": ".purplemist",
    "MISTExtract": ".extract",
}

_SUBMODULES = ('detector', 'mist', 'mist_tasks', 'question_writer', 'purplemist', 'extract')

__all__ = list(_EXPORTS)
__getattr__, __dir__ = _attach(__name__, _EXPORTS, _SUBMODULES)

if TYPE_CHECKING:  # pragma: no cover — for IDEs and type checkers only
    from olaverse.llm.detector import LIDNeural5
    from olaverse.llm.mist import MIST
    from olaverse.llm.mist_tasks import MISTTitleGenerator, MISTQuestionGenerator, QG_LANGUAGES
    from olaverse.llm.question_writer import MISTQuestionWriter, QW_LANGUAGES
    from olaverse.llm.purplemist import PurpleMIST
    from olaverse.llm.extract import MISTExtract
