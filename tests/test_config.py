
import pytest

from src.pr_agent.config import Settings, _positive_int


def test_settings_load_defaults(monkeypatch):
    monkeypatch.delenv("REVIEWER_PROVIDER", raising=False)
    monkeypatch.delenv("FIXER_PROVIDER", raising=False)
    monkeypatch.delenv("MAX_ROUNDS", raising=False)
    monkeypatch.delenv("MAX_THREADS_PER_PASS", raising=False)

    settings = Settings.from_env()

    assert settings.reviewer_provider == "openrouter"
    assert settings.fixer_provider == "ollama"
    assert settings.max_rounds == 3
    assert settings.max_threads_per_pass == 5


@pytest.mark.parametrize(
    "provider",
    ["invalid", "openai", "anthropic", ""],
)
def test_settings_reject_invalid_reviewer_provider(
    monkeypatch,
    provider,
):
    monkeypatch.setenv("REVIEWER_PROVIDER", provider)

    with pytest.raises(ValueError, match="must be openrouter, groq or ollama"):
        Settings.from_env()


@pytest.mark.parametrize(
    "provider",
    ["invalid", "openai", "anthropic", ""],
)
def test_settings_reject_invalid_fixer_provider(
    monkeypatch,
    provider,
):
    monkeypatch.setenv("FIXER_PROVIDER", provider)

    with pytest.raises(ValueError, match="must be openrouter, groq or ollama"):
        Settings.from_env()


def test_settings_validate_requires_github_token(monkeypatch):
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.delenv("GH_TOKEN", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    settings = Settings.from_env()

    with pytest.raises(ValueError, match="GITHUB_TOKEN"):
        settings.validate_for_runtime()


def test_settings_validate_requires_openrouter_key(monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "test-token")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setenv("REVIEWER_PROVIDER", "openrouter")
    monkeypatch.setenv("FIXER_PROVIDER", "ollama")

    settings = Settings.from_env()

    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        settings.validate_for_runtime()


def test_settings_validate_accepts_ollama_fixer(monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "test-token")
    monkeypatch.setenv("REVIEWER_PROVIDER", "ollama")
    monkeypatch.setenv("FIXER_PROVIDER", "ollama")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    settings = Settings.from_env()

    settings.validate_for_runtime()


@pytest.mark.parametrize(
    "value",
    ["0", "-1", "invalid"],
)
def test_positive_int_rejects_invalid_values(monkeypatch, value):
    monkeypatch.setenv("MAX_ROUNDS", value)

    with pytest.raises(ValueError):
        _positive_int("MAX_ROUNDS", 3)


def test_positive_int_returns_environment_value(monkeypatch):
    monkeypatch.setenv("MAX_ROUNDS", "7")

    assert _positive_int("MAX_ROUNDS", 3) == 7

def test_settings_loads_fixer_test_command(monkeypatch):
    monkeypatch.setenv(
        "FIXER_TEST_COMMAND",
        '["python", "-m", "pytest", "-q"]',
    )

    settings = Settings.from_env()

    assert settings.fixer_test_command == (
        "python",
        "-m",
        "pytest",
        "-q",
    )


def test_settings_fixer_test_command_defaults_to_none(monkeypatch):
    monkeypatch.delenv("FIXER_TEST_COMMAND", raising=False)

    settings = Settings.from_env()

    assert settings.fixer_test_command is None


@pytest.mark.parametrize(
    "value",
    [
        "invalid-json",
        "{}",
        "[]",
        '["python", ""]',
        '[1, 2]',
        '"pytest"',
    ],
)
def test_settings_rejects_invalid_fixer_test_command(monkeypatch, value):
    monkeypatch.setenv("FIXER_TEST_COMMAND", value)

    with pytest.raises(ValueError, match="FIXER_TEST_COMMAND"):
        Settings.from_env()


@pytest.mark.parametrize("role", ["REVIEWER", "FIXER"])
def test_groq_needs_only_its_own_key(monkeypatch, role):
    monkeypatch.setenv("GITHUB_TOKEN", "test-token")
    monkeypatch.setenv("REVIEWER_PROVIDER", "ollama")
    monkeypatch.setenv("FIXER_PROVIDER", "ollama")
    monkeypatch.setenv(f"{role}_PROVIDER", "groq")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        Settings.from_env().validate_for_runtime()

    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    Settings.from_env().validate_for_runtime()
