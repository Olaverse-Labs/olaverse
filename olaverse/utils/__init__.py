"""Shared utilities. ``audio`` (scipy) loads only when used."""
from typing import TYPE_CHECKING

from olaverse._lazy import attach as _attach

_EXPORTS = {
    "CURRENCIES": ".constants",
    "CONTINENTS": ".constants",
    "format_currency": ".constants",
    "save_audio": ".audio",
    "load_audio": ".audio",
}

_SUBMODULES = ('constants', 'audio', 'downloader')

__all__ = list(_EXPORTS)
__getattr__, __dir__ = _attach(__name__, _EXPORTS, _SUBMODULES)

if TYPE_CHECKING:  # pragma: no cover — for IDEs and type checkers only
    from olaverse.utils.constants import CURRENCIES, CONTINENTS, format_currency
    from olaverse.utils.audio import save_audio, load_audio
