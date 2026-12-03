"""Mocked Groq SDK boundary tests; no API key or network required."""

from types import SimpleNamespace

import pytest

from app.rag.llm import (
    GroqAuthenticationError,
    GroqChatService,
    GroqConfigurationError,
    GroqModelUnavailableError,
    GroqRateLimitError,
    GroqResponseError,
    GroqTransientError,
)


MODEL = "llama-3.3-70b-versatile"


class FakeClient:
    def __init__(self, *, model_record=None, completion=None):
        self.models = SimpleNamespace(retrieve=lambda _model: model_record or SimpleNamespace(
            id=MODEL, active=True, context_window=131072, max_completion_tokens=32768
        ))
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=completion or self._complete))
        self.calls = []

    def _complete(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            model=MODEL,
            choices=[SimpleNamespace(message=SimpleNamespace(content="Cell division. [S1]"))],
        )


def create_service(client, **kwargs):
    return GroqChatService(
        api_key="test-only-key",
        model=MODEL,
        client=client,
        sleep=lambda _seconds: None,
        **kwargs,
    )


def test_groq_service_checks_model_and_uses_supported_chat_parameters():
    client = FakeClient()
    service = create_service(client)
    messages = [{"role": "system", "content": "rules"}, {"role": "user", "content": "Q"}]

    answer = service.generate(messages, max_completion_tokens=512, estimated_input_tokens=100)

    assert answer == "Cell division. [S1]"
    assert len(client.calls) == 1
    assert client.calls[0]["model"] == MODEL
    assert client.calls[0]["messages"] == messages
    assert client.calls[0]["max_completion_tokens"] == 512
    assert client.calls[0]["temperature"] == 0.2


@pytest.mark.parametrize(
    "error,status,expected",
    [
        ("AuthenticationError", 401, GroqAuthenticationError),
        ("NotFoundError", 404, GroqModelUnavailableError),
        ("RateLimitError", 429, GroqRateLimitError),
        ("APITimeoutError", None, GroqTransientError),
    ],
)
def test_groq_error_classes_are_mapped_without_exposing_sdk_details(error, status, expected):
    class ProviderException(Exception):
        pass

    ProviderException.__name__ = error
    failure = ProviderException("secret request details")
    failure.status_code = status
    client = FakeClient(model_record=None)
    client.models.retrieve = lambda _model: (_ for _ in ()).throw(failure)
    service = create_service(client, max_retries=0)

    with pytest.raises(expected) as caught:
        service.verify_model()
    assert "secret request details" not in str(caught.value)


def test_transient_rate_limit_is_retried_once_when_configured():
    attempts = []

    class RateLimitError(Exception):
        status_code = 429

    def complete(**_kwargs):
        attempts.append(1)
        if len(attempts) == 1:
            raise RateLimitError("rate limit")
        return SimpleNamespace(
            model=MODEL,
            choices=[SimpleNamespace(message=SimpleNamespace(content="Recovered."))],
        )

    client = FakeClient(completion=complete)
    answer = create_service(client, max_retries=1).generate(
        [{"role": "user", "content": "Q"}],
        max_completion_tokens=100,
        estimated_input_tokens=50,
    )
    assert answer == "Recovered."
    assert len(attempts) == 2


def test_model_mismatch_empty_response_and_output_limit_are_rejected():
    wrong_model = FakeClient()
    wrong_model._complete = lambda **_kwargs: SimpleNamespace(
        model="some-other-model",
        choices=[SimpleNamespace(message=SimpleNamespace(content="Answer"))],
    )
    wrong_model.chat.completions.create = wrong_model._complete
    with pytest.raises(GroqModelUnavailableError):
        create_service(wrong_model).generate(
            [{"role": "user", "content": "Q"}],
            max_completion_tokens=100,
            estimated_input_tokens=50,
        )

    empty = FakeClient(completion=lambda **_kwargs: SimpleNamespace(
        model=MODEL,
        choices=[SimpleNamespace(message=SimpleNamespace(content="  "))],
    ))
    with pytest.raises(GroqResponseError):
        create_service(empty).generate(
            [{"role": "user", "content": "Q"}],
            max_completion_tokens=100,
            estimated_input_tokens=50,
        )

    with pytest.raises(GroqConfigurationError):
        create_service(FakeClient(model_record=SimpleNamespace(
            id=MODEL, active=True, context_window=2048, max_completion_tokens=128
        ))).generate(
            [{"role": "user", "content": "Q"}],
            max_completion_tokens=256,
            estimated_input_tokens=50,
        )


def test_missing_api_key_fails_without_attempting_import_or_request():
    with pytest.raises(GroqConfigurationError):
        GroqChatService(api_key="", model=MODEL)


def test_missing_groq_sdk_has_a_clear_setup_error(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "groq", None)
    service = GroqChatService(api_key="test-only-key", model=MODEL)
    with pytest.raises(GroqConfigurationError, match="Groq SDK is missing"):
        service.verify_model()
