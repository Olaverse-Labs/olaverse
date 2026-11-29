"""Olaverse Prism vision models."""
from typing import TYPE_CHECKING

from olaverse._lazy import attach as _attach

_EXPORTS = {
    "PrismUpscaler": ".prism",
    "PrismDenoiser": ".prism",
    "PrismSteganography": ".prism",
}

_SUBMODULES = ('prism',)

__all__ = list(_EXPORTS)
__getattr__, __dir__ = _attach(__name__, _EXPORTS, _SUBMODULES)

if TYPE_CHECKING:  # pragma: no cover — for IDEs and type checkers only
    from olaverse.vision.prism import PrismUpscaler, PrismDenoiser, PrismSteganography
