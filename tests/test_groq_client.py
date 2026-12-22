import httpx
import pytest

from unittest.mock import Mock
from types import SimpleNamespace

from groq import (
    RateLimitError,
    AuthenticationError,
    APIConnectionError,
    APIStatusError
)

from technical_knowledge_assistant.llm.groq_client import (
    GroqClient,
    GroqClientError
)

def test_groq_client_initialization():
    client = GroqClient(model="test-model")

    print("\n========== GROQ CLIENT ==========\n")
    print(f"Model: {client.model}")
    print(f"Client: {client.client}")
    print("\n======================================\n")

    assert client.model == "test-model"
    assert client.client is not None


def test_groq_generate_response():
    client = GroqClient(model="openai/gpt-oss-120b")

    response = client.generate(
        "Explain what Docker is in two sentences."
    )

    print("\n========== GROQ RESPONSE ==========\n")
    print(response)
    print("\n===================================\n")

    assert isinstance(response, str)
    assert len(response) > 0

def create_status_error(error_class, status_code):
    request = httpx.Request(
        "POST",
        "https://api.groq.com/openai/v1/chat/completions"
    )

    response = httpx.Response(
        status_code,
        request=request
    )

    return error_class(
        message=f"HTTP {status_code} error",
        response=response,
        body=None
    )


def test_groq_rate_limit_error(monkeypatch):
    client = GroqClient(model="test-model")

    error = create_status_error(RateLimitError, 429)

    monkeypatch.setattr(
        client.client.chat.completions,
        "create",
        Mock(side_effect=error)
    )

    with pytest.raises(GroqClientError, match="rate limit exceeded"):
        client.generate("Test prompt")


def test_groq_authentication_error(monkeypatch):
    client = GroqClient(model="test-model")

    error = create_status_error(AuthenticationError, 401)

    monkeypatch.setattr(
        client.client.chat.completions,
        "create",
        Mock(side_effect=error)
    )

    with pytest.raises(GroqClientError, match="authentication failed"):
        client.generate("Test prompt")


def test_groq_connection_error(monkeypatch):
    client = GroqClient(model="test-model")

    request = httpx.Request(
        "POST",
        "https://api.groq.com/openai/v1/chat/completions"
    )

    error = APIConnectionError(
        message="Connection failed",
        request=request
    )

    monkeypatch.setattr(
        client.client.chat.completions,
        "create",
        Mock(side_effect=error)
    )

    with pytest.raises(GroqClientError, match="Unable to connect"):
        client.generate("Test prompt")


def test_groq_api_status_error(monkeypatch):
    client = GroqClient(model="test-model")

    error = create_status_error(APIStatusError, 500)

    monkeypatch.setattr(
        client.client.chat.completions,
        "create",
        Mock(side_effect=error)
    )

    with pytest.raises(GroqClientError, match="HTTP 500"):
        client.generate("Test prompt")


def test_groq_empty_response(monkeypatch):
    client = GroqClient(model="test-model")

    fake_response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=None)
            )
        ]
    )

    monkeypatch.setattr(
        client.client.chat.completions,
        "create",
        Mock(return_value=fake_response)
    )

    with pytest.raises(
        GroqClientError,
        match="empty response"
    ):
        client.generate("Test prompt")


def test_groq_unexpected_error(monkeypatch):
    client = GroqClient(model="test-model")

    monkeypatch.setattr(
        client.client.chat.completions,
        "create",
        Mock(side_effect=RuntimeError("Unexpected failure"))
    )

    with pytest.raises(
        GroqClientError,
        match="Unexpected error"
    ):
        client.generate("Test prompt")
