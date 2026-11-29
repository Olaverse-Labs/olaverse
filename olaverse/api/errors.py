"""Exceptions raised by the Olaverse API client.

Each HTTP status the API documents maps to its own subclass of :class:`APIError`,
so callers can catch exactly the case they handle (``except InsufficientCredit``)
or everything at once (``except APIError``).
"""

from __future__ import annotations

from typing import Any, List, Optional


class APIError(Exception):
    """An error response from the Olaverse API.

    Attributes:
        status: HTTP status code, or ``None`` for connection failures.
        message: Short description from the API's ``error.message``.
        detail: Full description from the API's ``detail`` (for 422, every
            invalid field).
        body: The parsed response body, if any.
    """

    def __init__(self, message: str, status: Optional[int] = None,
                 detail: Optional[str] = None, body: Any = None):
        super().__init__(f"[{status}] {message}" if status else message)
        self.status = status
        self.message = message
        self.detail = detail if detail is not None else message
        self.body = body


class BadRequest(APIError):
    """400: empty field, unknown model or language, mismatched hints."""


class AuthenticationError(APIError):
    """401: API key missing or wrong. 403: IP blocked after repeated bad keys."""


class InsufficientCredit(APIError):
    """402: credit balance is zero. Add credit in the developer console."""


class RequestTooLarge(APIError):
    """413: input too long for the model, or body over the size limit. Split it."""


class ValidationError(APIError):
    """422: wrong types or out-of-range values. ``detail`` lists every field."""


class RateLimited(APIError):
    """429: rate limit used up (600 requests/minute per account)."""


class ServerError(APIError):
    """5xx: the model service failed. Safe to retry."""


class APIConnectionError(APIError):
    """The request never got a response: DNS, TLS, timeout or a dropped connection."""


class BatchError(APIError):
    """Some items in a batched call failed; the others succeeded.

    Attributes:
        results: One entry per input, in input order. Successful items hold
            their result; failed items hold the :class:`APIError` for that item.
        errors: ``[(index, APIError), ...]`` for the failed items only.
    """

    def __init__(self, results: List[Any], errors: List[tuple]):
        n = len(errors)
        first = errors[0][1]
        super().__init__(
            f"{n} of {len(results)} items failed; first (index {errors[0][0]}): {first.message}",
            status=first.status,
        )
        self.results = results
        self.errors = errors


_BY_STATUS = {
    400: BadRequest,
    401: AuthenticationError,
    402: InsufficientCredit,
    403: AuthenticationError,
    413: RequestTooLarge,
    422: ValidationError,
    429: RateLimited,
}


def error_for_status(status: int, body: Any) -> APIError:
    """Build the right :class:`APIError` subclass from a status and parsed body.

    The API's error body is ``{"error": {"code", "message"}, "detail"}``; the
    gateway's 429 body is ``{"success": false, "message"}``. Anything else
    (an HTML error page from a proxy, say) falls back to the raw text.
    """
    message = detail = None
    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict):
            message = err.get("message")
        elif isinstance(err, str):
            message = err
        message = message or body.get("message")
        detail = body.get("detail")
        if isinstance(detail, (list, dict)):
            detail = str(detail)
    elif isinstance(body, str) and body.strip():
        message = body.strip()[:500]
    message = message or detail or f"HTTP {status}"

    cls = _BY_STATUS.get(status) or (ServerError if status >= 500 else APIError)
    return cls(message, status=status, detail=detail, body=body)
