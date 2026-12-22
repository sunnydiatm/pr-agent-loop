
import json
from types import SimpleNamespace

import pytest

from pydantic import ValidationError

from src.pr_agent.schemas import FindingVerificationResult

from src.pr_agent import llm_client
from src.pr_agent.schemas import ReviewResult


def test_client_for_openrouter(monkeypatch):
    captured = {}

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setenv(
        "OPENROUTER_BASE_URL",
        "https://openrouter.example/v1",
    )

    def fake_openai(**kwargs):
        captured.update(kwargs)
        return "fake-client"

    monkeypatch.setattr(llm_client, "OpenAI", fake_openai)

    result = llm_client._client_for("openrouter")

    assert result == "fake-client"
    assert captured["api_key"] == "test-key"
    assert captured["base_url"] == "https://openrouter.example/v1"
    assert captured["timeout"] == 120
    assert captured["max_retries"] == 2


def test_client_for_openrouter_requires_api_key(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        llm_client._client_for("openrouter")


def test_client_for_groq(monkeypatch):
    captured = {}
    monkeypatch.setenv("GROQ_API_KEY", "groq-key")
    monkeypatch.setenv("OPENROUTER_API_KEY", "openrouter-key")
    monkeypatch.delenv("GROQ_BASE_URL", raising=False)
    monkeypatch.setattr(llm_client, "OpenAI", lambda **kwargs: captured.update(kwargs))

    llm_client._client_for("groq")

    assert captured["api_key"] == "groq-key"
    assert captured["base_url"] == "https://api.groq.com/openai/v1"


def test_client_for_groq_requires_api_key(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        llm_client._client_for("groq")


def test_client_for_ollama(monkeypatch):
    captured = {}

    monkeypatch.setenv("OLLAMA_API_KEY", "ollama-test")
    monkeypatch.setenv(
        "OLLAMA_BASE_URL",
        "http://localhost:11434/v1",
    )

    def fake_openai(**kwargs):
        captured.update(kwargs)
        return "fake-client"

    monkeypatch.setattr(llm_client, "OpenAI", fake_openai)

    result = llm_client._client_for("ollama")

    assert result == "fake-client"
    assert captured["api_key"] == "ollama-test"
    assert captured["base_url"] == "http://localhost:11434/v1"
    assert captured["timeout"] == 180
    assert captured["max_retries"] == 1


def test_client_for_ollama_uses_default_api_key(monkeypatch):
    captured = {}

    monkeypatch.delenv("OLLAMA_API_KEY", raising=False)

    monkeypatch.setattr(
        llm_client,
        "OpenAI",
        lambda **kwargs: captured.update(kwargs) or "fake-client",
    )

    llm_client._client_for("ollama")

    assert captured["api_key"] == "ollama"


def test_client_for_rejects_unsupported_provider():
    with pytest.raises(ValueError, match="Unsupported provider"):
        llm_client._client_for("unsupported")


@pytest.mark.parametrize(
    "value, expected",
    [
        ('{"summary": "ok"}', '{"summary": "ok"}'),
        ('  {"summary": "ok"}  ', '{"summary": "ok"}'),
        ('```json\n{"summary": "ok"}\n```', '{"summary": "ok"}'),
        ('```\n{"summary": "ok"}\n```', '{"summary": "ok"}'),
        ('```JSON\n{"summary": "ok"}\n```', '{"summary": "ok"}'),
    ],
)
def test_strip_code_fences(value, expected):
    assert llm_client._strip_code_fences(value) == expected


def test_strip_code_fences_leaves_unwrapped_text_unchanged():
    value = '{"summary": "ok"}'

    assert llm_client._strip_code_fences(value) == value


def make_fake_client(content):
    return SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=lambda **kwargs: SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(content=content)
                        )
                    ]
                )
            )
        )
    )


def test_generate_structured_parses_json(monkeypatch):
    payload = {
        "summary": "Review completed",
        "approve": True,
        "comments": [],
    }

    monkeypatch.setattr(
        llm_client,
        "_client_for",
        lambda provider: make_fake_client(json.dumps(payload)),
    )

    result = llm_client.generate_structured(
        provider="ollama",
        model="test-model",
        system_prompt="System prompt",
        user_prompt="User prompt",
        schema=ReviewResult,
    )

    assert isinstance(result, ReviewResult)
    assert result.summary == "Review completed"
    assert result.approve is True
    assert result.comments == []


def test_generate_structured_parses_json_inside_code_fences(monkeypatch):
    content = """\
```json
{
    "summary": "Review completed",
    "approve": true,
    "comments": []
}
```
"""

    monkeypatch.setattr(
        llm_client,
        "_client_for",
        lambda provider: make_fake_client(content),
    )

    result = llm_client.generate_structured(
        provider="ollama",
        model="test-model",
        system_prompt="System prompt",
        user_prompt="User prompt",
        schema=ReviewResult,
    )

    assert result.summary == "Review completed"


def test_generate_structured_sends_expected_request(monkeypatch):
    captured = {}

    def fake_create(**kwargs):
        captured.update(kwargs)

        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content='{"summary": "ok", "approve": true, "comments": []}'
                    )
                )
            ]
        )

    fake_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=fake_create)
        )
    )

    monkeypatch.setattr(
        llm_client,
        "_client_for",
        lambda provider: fake_client,
    )

    llm_client.generate_structured(
        provider="ollama",
        model="my-model",
        system_prompt="System instructions",
        user_prompt="Review this code",
        schema=ReviewResult,
    )

    assert captured["model"] == "my-model"
    assert captured["temperature"] == 0.1
    assert captured["response_format"] == {"type": "json_object"}
    assert captured["messages"] == [
        {"role": "system", "content": "System instructions"},
        {"role": "user", "content": "Review this code"},
    ]


def test_generate_structured_rejects_empty_response(monkeypatch):
    monkeypatch.setattr(
        llm_client,
        "_client_for",
        lambda provider: make_fake_client(None),
    )

    with pytest.raises(RuntimeError, match="empty response"):
        llm_client.generate_structured(
            provider="ollama",
            model="test-model",
            system_prompt="System",
            user_prompt="User",
            schema=ReviewResult,
        )


def test_generate_structured_rejects_invalid_json(monkeypatch):
    monkeypatch.setattr(
        llm_client,
        "_client_for",
        lambda provider: make_fake_client("not valid json"),
    )

    with pytest.raises(RuntimeError, match="invalid JSON"):
        llm_client.generate_structured(
            provider="ollama",
            model="test-model",
            system_prompt="System",
            user_prompt="User",
            schema=ReviewResult,
        )


def test_generate_structured_rejects_invalid_schema(monkeypatch):
    monkeypatch.setattr(
        llm_client,
        "_client_for",
        lambda provider: make_fake_client(
            '{"summary": "", "approve": true, "comments": []}'
        ),
    )

    with pytest.raises(ValueError):
        llm_client.generate_structured(
            provider="ollama",
            model="test-model",
            system_prompt="System",
            user_prompt="User",
            schema=ReviewResult,
        )


def test_generate_structured_propagates_api_errors(monkeypatch):
    def fail_create(**kwargs):
        raise RuntimeError("Simulated API failure")

    fake_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=fail_create)
        )
    )

    monkeypatch.setattr(
        llm_client,
        "_client_for",
        lambda provider: fake_client,
    )

    with pytest.raises(RuntimeError, match="Simulated API failure"):
        llm_client.generate_structured(
            provider="ollama",
            model="test-model",
            system_prompt="System",
            user_prompt="User",
            schema=ReviewResult,
        )

def test_generate_structured_rejects_unexpected_schema_fields(monkeypatch):
    content = json.dumps({
        "findings": [
            {
                "index": 0,
                "verdict": "VALID",
                "reason": "Supported.",
            }
        ]
    })

    monkeypatch.setattr(
        llm_client,
        "_client_for",
        lambda provider: make_fake_client(content),
    )

    with pytest.raises(ValidationError):
        llm_client.generate_structured(
            provider="ollama",
            model="test-model",
            system_prompt="System",
            user_prompt="User",
            schema=FindingVerificationResult,
        )
