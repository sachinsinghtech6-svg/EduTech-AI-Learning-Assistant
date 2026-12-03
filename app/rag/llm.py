"""Groq SDK boundary with explicit model checks and bounded transient retries."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from flask import current_app


logger = logging.getLogger(__name__)


class GroqServiceError(RuntimeError):
    """Safe, user-facing provider error without SDK details or credentials."""

    code = "groq_unavailable"
    retryable = False


class GroqConfigurationError(GroqServiceError):
    code = "groq_not_configured"


class GroqAuthenticationError(GroqServiceError):
    code = "groq_authentication_failed"


class GroqModelUnavailableError(GroqServiceError):
    code = "groq_model_unavailable"


class GroqRateLimitError(GroqServiceError):
    code = "groq_rate_limited"
    retryable = True


class GroqTransientError(GroqServiceError):
    code = "groq_temporarily_unavailable"
    retryable = True


class GroqRequestError(GroqServiceError):
    code = "groq_request_rejected"


class GroqResponseError(GroqServiceError):
    code = "groq_invalid_response"


@dataclass(frozen=True)
class ModelDetails:
    model_identifier: str
    context_window: int | None
    max_completion_tokens: int | None


@dataclass(frozen=True)
class GenerationResult:
    """Completion content and provider-reported usage when available."""

    text: str
    model_identifier: str
    input_tokens: int | None
    output_tokens: int | None


def _field(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, dict):
        return value.get(name, default)
    return getattr(value, name, default)


def _status_code(error: BaseException) -> int | None:
    value = getattr(error, "status_code", None)
    if isinstance(value, int):
        return value
    response = getattr(error, "response", None)
    status = getattr(response, "status_code", None)
    return status if isinstance(status, int) else None


def _retry_after(error: BaseException) -> float | None:
    response = getattr(error, "response", None)
    headers = getattr(response, "headers", None)
    if not headers:
        return None
    try:
        value = float(headers.get("retry-after"))
    except (TypeError, ValueError):
        return None
    return min(2.0, max(0.0, value))


def _classify(error: BaseException) -> GroqServiceError:
    status = _status_code(error)
    name = type(error).__name__
    if status == 401 or name == "AuthenticationError":
        return GroqAuthenticationError(
            "Groq rejected the configured API key. Check GROQ_API_KEY."
        )
    if status in {403, 404} or name in {"PermissionDeniedError", "NotFoundError"}:
        return GroqModelUnavailableError(
            "The configured Groq model is unavailable to this account. Check GROQ_MODEL and account access."
        )
    if status == 429 or name == "RateLimitError":
        return GroqRateLimitError(
            "Groq is rate limiting requests. Wait briefly and try again."
        )
    if (status is not None and (status == 408 or status == 409 or status >= 500)) or name in {
        "APIConnectionError",
        "APITimeoutError",
        "TimeoutError",
        "ConnectionError",
    }:
        return GroqTransientError(
            "Groq could not complete the request right now. Try again shortly."
        )
    return GroqRequestError(
        "Groq rejected the completion request. Check the configured model and request limits."
    )


class GroqChatService:
    """Small injectable wrapper around Groq chat completions."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        timeout: float = 60.0,
        max_retries: int = 1,
        client: Any | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not api_key or not api_key.strip():
            raise GroqConfigurationError(
                "Groq is not configured. Add GROQ_API_KEY to the local environment."
            )
        if not model or not model.strip():
            raise GroqConfigurationError("Set GROQ_MODEL to a model identifier.")
        self.model = model.strip()
        self.timeout = timeout
        self.max_retries = max(0, min(2, int(max_retries)))
        self._sleep = sleep
        self._client = client
        self._api_key = api_key
        self._model_details: ModelDetails | None = None
        self._verification_lock = threading.Lock()

    def _client_instance(self):
        if self._client is None:
            try:
                from groq import Groq
            except ImportError as exc:
                raise GroqConfigurationError(
                    "The Groq SDK is missing. Install project dependencies from requirements.txt."
                ) from exc
            self._client = Groq(
                api_key=self._api_key,
                timeout=self.timeout,
                # Retries are managed below so the total number of attempts is bounded.
                max_retries=0,
            )
        return self._client

    def _with_retry(self, operation: Callable[[], Any], *, action: str) -> Any:
        for attempt in range(self.max_retries + 1):
            try:
                return operation()
            except GroqServiceError:
                raise
            except Exception as exc:
                safe_error = _classify(exc)
                if not safe_error.retryable or attempt >= self.max_retries:
                    raise safe_error from exc
                delay = _retry_after(exc)
                if delay is None:
                    delay = min(1.0, 0.2 * (2**attempt))
                logger.warning("Groq %s attempt failed; retrying once if configured.", action)
                self._sleep(delay)
        raise GroqTransientError("Groq could not complete the request right now.")

    def verify_model(self) -> ModelDetails:
        """Check that this API account can retrieve the explicitly configured model."""
        if self._model_details is not None:
            return self._model_details
        with self._verification_lock:
            if self._model_details is not None:
                return self._model_details
            client = self._client_instance()
            try:
                if "/" in self.model:
                    # Groq's single-model retrieve endpoint returns 404 for
                    # slash-named IDs such as openai/gpt-oss-120b. The account
                    # model list exposes these IDs, so match the exact ID there.
                    model_page = self._with_retry(
                        lambda: client.models.list(), action="model list"
                    )
                    records = _field(model_page, "data", ())
                    if not isinstance(records, (list, tuple)):
                        records = ()
                    record = next(
                        (
                            item
                            for item in records
                            if _field(item, "id") == self.model
                        ),
                        None,
                    )
                    if record is None:
                        raise GroqModelUnavailableError(
                            "The configured Groq model is not available to this account. "
                            "Check GROQ_MODEL and account access."
                        )
                else:
                    record = self._with_retry(
                        lambda: client.models.retrieve(self.model), action="model check"
                    )
            except GroqServiceError:
                raise
            active = _field(record, "active")
            returned_id = _field(record, "id", self.model)
            if active is False or returned_id != self.model:
                raise GroqModelUnavailableError(
                    "The configured Groq model is inactive or does not match the requested identifier."
                )
            context_window = _field(record, "context_window")
            max_completion = _field(record, "max_completion_tokens")
            details = ModelDetails(
                model_identifier=self.model,
                context_window=context_window if isinstance(context_window, int) else None,
                max_completion_tokens=max_completion if isinstance(max_completion, int) else None,
            )
            self._model_details = details
            return details

    def generate(
        self,
        messages: Sequence[dict[str, str]],
        *,
        max_completion_tokens: int,
        estimated_input_tokens: int,
    ) -> str:
        return self.generate_result(
            messages,
            max_completion_tokens=max_completion_tokens,
            estimated_input_tokens=estimated_input_tokens,
        ).text

    def generate_result(
        self,
        messages: Sequence[dict[str, str]],
        *,
        max_completion_tokens: int,
        estimated_input_tokens: int,
        temperature: float = 0.2,
    ) -> GenerationResult:
        """Generate an answer and preserve token counts supplied by Groq."""
        details = self.verify_model()
        if details.max_completion_tokens is not None and max_completion_tokens > details.max_completion_tokens:
            raise GroqConfigurationError(
                "RAG_MAX_COMPLETION_TOKENS exceeds the configured model's output limit."
            )
        if (
            details.context_window is not None
            and estimated_input_tokens + max_completion_tokens > details.context_window
        ):
            raise GroqConfigurationError(
                "The configured question and evidence exceed this model's context window."
            )
        client = self._client_instance()
        response = self._with_retry(
            lambda: client.chat.completions.create(
                model=self.model,
                messages=list(messages),
                max_completion_tokens=max_completion_tokens,
                temperature=temperature,
            ),
            action="completion",
        )
        returned_model = _field(response, "model", self.model)
        if returned_model and returned_model != self.model:
            raise GroqModelUnavailableError(
                "Groq returned a different model than GROQ_MODEL; no model substitution is allowed."
            )
        choices = _field(response, "choices")
        if not choices:
            raise GroqResponseError("Groq returned an empty answer. Please try again.")
        message = _field(choices[0], "message")
        content = _field(message, "content")
        if not isinstance(content, str) or not content.strip():
            raise GroqResponseError("Groq returned an empty answer. Please try again.")
        usage = _field(response, "usage")
        prompt_tokens = _field(usage, "prompt_tokens")
        completion_tokens = _field(usage, "completion_tokens")
        return GenerationResult(
            text=content.strip(),
            model_identifier=returned_model or self.model,
            input_tokens=prompt_tokens if isinstance(prompt_tokens, int) and not isinstance(prompt_tokens, bool) else None,
            output_tokens=completion_tokens if isinstance(completion_tokens, int) and not isinstance(completion_tokens, bool) else None,
        )


def groq_service_from_config() -> GroqChatService:
    """Create or reuse this Flask process's configured Groq client."""
    api_key = current_app.config.get("GROQ_API_KEY")
    model = current_app.config.get("GROQ_MODEL", "llama-3.3-70b-versatile")
    if not api_key:
        raise GroqConfigurationError(
            "Groq is not configured. Add GROQ_API_KEY to the local environment."
        )
    cache = current_app.extensions.setdefault("edutech_groq_services", {})
    # Hash the secret for an in-memory cache key; never put it in logs or responses.
    import hashlib

    credential_fingerprint = hashlib.sha256(api_key.encode("utf-8")).hexdigest()
    cache_key = (credential_fingerprint, model)
    service = cache.get(cache_key)
    if service is None:
        service = GroqChatService(
            api_key=api_key,
            model=model,
            timeout=float(current_app.config.get("GROQ_TIMEOUT_SECONDS", 60.0)),
            max_retries=int(current_app.config.get("GROQ_MAX_RETRIES", 1)),
        )
        cache[cache_key] = service
    return service
