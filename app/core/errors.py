"""Application error taxonomy.

Every failure the API can return deliberately is one of these. They carry a
stable machine-readable ``code`` so clients can branch on the kind of problem
without parsing prose, and a ``status_code`` so handlers never pick one.
"""

from __future__ import annotations

from typing import Any


class AppError(Exception):
    """Base class for expected, client-communicable failures."""

    status_code: int = 500
    code: str = "internal_error"
    message: str = "An unexpected error occurred."

    def __init__(
        self,
        message: str | None = None,
        *,
        code: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        self.message = message or self.message
        self.code = code or self.code
        self.details = details or {}
        super().__init__(self.message)

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"error": {"code": self.code, "message": self.message}}
        if self.details:
            payload["error"]["details"] = self.details
        return payload


class NotFoundError(AppError):
    status_code = 404
    code = "not_found"
    message = "The requested resource does not exist."


class ConflictError(AppError):
    status_code = 409
    code = "conflict"
    message = "The request conflicts with the current state of the resource."


class ValidationError(AppError):
    status_code = 422
    code = "validation_error"
    message = "The request payload is invalid."


class AuthenticationError(AppError):
    status_code = 401
    code = "unauthenticated"
    message = "Valid credentials are required."


class ForbiddenError(AppError):
    status_code = 403
    code = "forbidden"
    message = "You do not have permission to perform this action."


class TenantResolutionError(AppError):
    status_code = 400
    code = "tenant_unresolved"
    message = "The request could not be attributed to an organisation."


class RateLimitError(AppError):
    status_code = 429
    code = "rate_limited"
    message = "Too many requests. Please slow down."

    def __init__(self, retry_after_seconds: int = 60, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.retry_after_seconds = retry_after_seconds
        self.details.setdefault("retry_after_seconds", retry_after_seconds)


class LLMError(AppError):
    """A language model call failed in a way the caller should hear about."""

    status_code = 503
    code = "llm_unavailable"
    message = "The language model is currently unavailable. Please try again."


class LLMContentError(LLMError):
    """The model responded, but not in a usable shape."""

    status_code = 502
    code = "llm_bad_response"
    message = "The language model returned an unusable response."


class DocumentProcessingError(AppError):
    status_code = 422
    code = "document_unprocessable"
    message = "The document could not be processed."


class UpstreamError(AppError):
    status_code = 502
    code = "upstream_error"
    message = "A dependency of this service failed."
