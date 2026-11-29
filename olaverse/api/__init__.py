"""Client for the hosted Olaverse API (https://docs.olaverselab.com)."""
from typing import TYPE_CHECKING

from olaverse._lazy import attach as _attach

_EXPORTS = {
    "Client": ".client",
    "DEFAULT_BASE_URL": ".client",
    "LanguageResult": ".types",
    "Questions": ".types",
    "Extraction": ".types",
    "Decision": ".types",
    "APIError": ".errors",
    "APIConnectionError": ".errors",
    "AuthenticationError": ".errors",
    "BadRequest": ".errors",
    "BatchError": ".errors",
    "InsufficientCredit": ".errors",
    "RateLimited": ".errors",
    "RequestTooLarge": ".errors",
    "ServerError": ".errors",
    "ValidationError": ".errors",
}

_SUBMODULES = ("client", "types", "errors")

__all__ = list(_EXPORTS)
__getattr__, __dir__ = _attach(__name__, _EXPORTS, _SUBMODULES)

if TYPE_CHECKING:  # pragma: no cover — for IDEs and type checkers only
    from olaverse.api.client import Client, DEFAULT_BASE_URL
    from olaverse.api.types import LanguageResult, Questions, Extraction, Decision
    from olaverse.api.errors import (
        APIError, APIConnectionError, AuthenticationError, BadRequest, BatchError,
        InsufficientCredit, RateLimited, RequestTooLarge, ServerError, ValidationError,
    )
