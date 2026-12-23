"""Provider failures should be explained, not shown as tracebacks."""

from types import SimpleNamespace
from unittest.mock import Mock

import openai
import pytest
import requests
from github import GithubException

from src.pr_agent import cli, llm_client, pipeline, reviewer
from src.pr_agent.llm_client import LLMServiceError
from src.pr_agent.schemas import LineCommentItem, ReviewResult

try:
    import httpx
except ImportError:  # Newer OpenAI releases use the renamed package.
    import httpx2 as httpx

REQUEST = httpx.Request("POST", "http://test")


def status_error(status, message="provider message"):
    kind = {
        401: openai.AuthenticationError,
        404: openai.NotFoundError,
        429: openai.RateLimitError,
    }.get(status, openai.APIStatusError)
    response = httpx.Response(status, request=REQUEST)
    return kind(message, response=response, body=None)


@pytest.mark.parametrize(
    ("provider", "error", "expected"),
    [
        ("openrouter", status_error(429, "free-models-per-day"), "free-models-per-day"),
        ("openrouter", status_error(401), "OPENROUTER_API_KEY"),
        ("openrouter", status_error(402), "credits"),
        ("openrouter", status_error(404), "could not find the model some-model"),
        ("groq", status_error(401), "GROQ_API_KEY"),
        ("groq", status_error(404), "Groq could not find the model some-model"),
        ("groq", status_error(413), "REVIEW_BATCH_CHARS"),
        ("groq", status_error(429), "Groq's rate limit"),
        ("groq", openai.APIConnectionError(request=REQUEST), "GROQ_BASE_URL"),
        ("ollama", status_error(404), "ollama pull some-model"),
        ("ollama", openai.APIConnectionError(request=REQUEST), "ollama serve"),
        ("openrouter", openai.APIConnectionError(request=REQUEST), "internet"),
        ("ollama", openai.APITimeoutError(request=REQUEST), "too long"),
        ("openrouter", status_error(500, "upstream down"), "upstream down"),
    ],
)
def test_provider_errors_are_explained(monkeypatch, provider, error, expected):
    create = Mock(side_effect=error)
    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    monkeypatch.setattr(llm_client, "_client_for", lambda _: client)

    with pytest.raises(LLMServiceError, match=expected):
        llm_client.generate_structured(
            provider=provider,
            model="some-model",
            system_prompt="s",
            user_prompt="u",
            schema=ReviewResult,
        )


def test_json_rejected_by_groq_is_asked_for_again(monkeypatch):
    rejected = status_error(400, "Failed to validate JSON")
    rejected.code = "json_validate_failed"
    message = SimpleNamespace(content='{"summary": "s", "comments": []}')
    reply = SimpleNamespace(choices=[SimpleNamespace(message=message)])
    create = Mock(side_effect=[rejected, reply])
    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    monkeypatch.setattr(llm_client, "_client_for", lambda _: client)

    result = reviewer._with_retry(
        lambda: llm_client.generate_structured(
            provider="groq",
            model="m",
            system_prompt="s",
            user_prompt="u",
            schema=ReviewResult,
        )
    )

    assert result.summary == "s"
    assert create.call_count == 2


def test_provider_errors_are_not_retried():
    call = Mock(side_effect=LLMServiceError("rate limit"))

    with pytest.raises(LLMServiceError):
        reviewer._with_retry(call)

    call.assert_called_once()


def test_command_ends_with_the_message_and_notes():
    error = LLMServiceError("rate limit")
    error.add_note("No review was posted.")

    with pytest.raises(SystemExit) as caught, cli.readable_errors():
        raise error

    assert str(caught.value) == "\nError: rate limit\nNo review was posted."


def test_other_errors_are_left_alone():
    with pytest.raises(KeyError), cli.readable_errors():
        raise KeyError("bug")


@pytest.mark.parametrize(
    ("failing", "note"),
    [("run_review", "No review was posted"), ("run_fix_pass", "No files were changed")],
)
def test_loop_says_what_was_and_was_not_done(monkeypatch, tmp_path, failing, note):
    settings = SimpleNamespace(
        validate_for_runtime=lambda: None,
        reviewer_provider="ollama",
        fixer_provider="ollama",
        max_threads_per_pass=5,
        fixer_test_command=("true",),
    )
    review = ReviewResult(
        summary="s",
        comments=[LineCommentItem(path="a.py", line=1, severity="NIT", body="b")],
    )
    review._head_branch, review._head_sha = "branch", "sha"
    monkeypatch.setattr(pipeline.Settings, "from_env", lambda: settings)
    monkeypatch.setattr(pipeline, "is_fork_pr", lambda *a: False)
    monkeypatch.setattr(pipeline, "get_pr_head", lambda *a: ("branch", "sha"))
    monkeypatch.setattr(pipeline, "ensure_on_pr_commit", lambda *a: None)
    monkeypatch.setattr(pipeline, "run_review", Mock(return_value=review))
    monkeypatch.setattr(pipeline, "run_fix_pass", Mock(return_value=1))
    monkeypatch.setattr(
        pipeline, failing, Mock(side_effect=LLMServiceError("rate limit"))
    )

    with pytest.raises(LLMServiceError) as caught:
        pipeline.run_pr_loop(tmp_path, "o/r", 1, 1)

    assert note in caught.value.__notes__[0]


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (GithubException(401, {"message": "Bad credentials"}, {}), "GITHUB_TOKEN"),
        (GithubException(404, {"message": "Not Found"}, {}), "--repo and --pr"),
        (GithubException(403, {"message": "rate limit"}, {}), "rate limit"),
        (GithubException(500, None, {}), "could not complete"),
        (requests.ConnectionError("dns"), "Could not reach GitHub"),
        (RuntimeError("Refusing to run"), "Refusing to run"),
        (ValueError("Set GITHUB_TOKEN"), "Set GITHUB_TOKEN"),
    ],
)
def test_expected_failures_are_explained(monkeypatch, error, expected):
    monkeypatch.delenv("PR_AGENT_DEBUG", raising=False)

    with pytest.raises(SystemExit) as caught, cli.readable_errors():
        raise error

    assert expected in str(caught.value)


def test_debug_mode_shows_the_original_error(monkeypatch):
    monkeypatch.setenv("PR_AGENT_DEBUG", "1")

    with pytest.raises(RuntimeError, match="details"), cli.readable_errors():
        raise RuntimeError("details")


@pytest.mark.parametrize("value", ["repo", "o/r/x", "https://github.com/o/r", "/r", ""])
def test_mistyped_repository_is_rejected(monkeypatch, capsys, value):
    monkeypatch.setattr(reviewer, "load_dotenv", lambda: None)
    monkeypatch.setattr("sys.argv", ["reviewer", "--repo", value, "--pr", "1"])

    with pytest.raises(SystemExit):
        reviewer.main()

    assert "owner/repository" in capsys.readouterr().err


def test_blank_pr_number_setting_is_explained(monkeypatch, capsys):
    monkeypatch.setattr(pipeline, "load_dotenv", lambda: None)
    monkeypatch.setenv("TEST_PR_NUMBER", "")
    monkeypatch.setattr("sys.argv", ["pipeline", "--repo", "o/r", "--path", "."])

    with pytest.raises(SystemExit):
        pipeline.main()

    assert "TEST_PR_NUMBER" in capsys.readouterr().err


# Short rate limits are waited out


@pytest.fixture
def ask(monkeypatch):
    """Send one request with scripted outcomes and a fake clock."""
    clock = SimpleNamespace(now=0.0, waits=[])

    def sleep(seconds):
        clock.waits.append(seconds)
        clock.now += seconds

    monkeypatch.setattr(
        llm_client, "time", SimpleNamespace(sleep=sleep, monotonic=lambda: clock.now)
    )

    def run(create):
        client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create))
        )
        monkeypatch.setattr(llm_client, "_client_for", lambda _: client)
        return llm_client.generate_structured(
            provider="groq",
            model="m",
            system_prompt="s",
            user_prompt="u",
            schema=ReviewResult,
        )

    run.clock = clock
    return run


def limited(retry_after=None):
    error = status_error(429, "limit")
    if retry_after is not None:
        error.response.headers["retry-after"] = retry_after
    return error


def test_short_rate_limits_are_waited_out(ask, capsys):
    message = SimpleNamespace(content='{"summary": "s", "comments": []}')
    reply = SimpleNamespace(choices=[SimpleNamespace(message=message)])

    result = ask(Mock(side_effect=[limited("8"), limited("2.5"), limited("60"), reply]))

    assert result.summary == "s"
    assert ask.clock.waits == [9, 3.5, 61]
    assert "Groq's rate limit was reached. Waiting 9 seconds" in capsys.readouterr().out


@pytest.mark.parametrize("retry_after", [None, "864", "soon", "nan", "-5"])
def test_other_rate_limits_stop_straight_away(ask, retry_after):
    create = Mock(side_effect=limited(retry_after))

    with pytest.raises(LLMServiceError, match="Groq's rate limit"):
        ask(create)

    create.assert_called_once()
    assert ask.clock.waits == []


def test_waiting_for_a_rate_limit_ends(ask):
    with pytest.raises(LLMServiceError, match="Groq's rate limit"):
        ask(Mock(side_effect=limited("50")))

    assert 200 < sum(ask.clock.waits) <= llm_client.MAX_RATE_LIMIT_TOTAL


def test_other_errors_are_not_waited_for(ask):
    create = Mock(side_effect=status_error(500))

    with pytest.raises(LLMServiceError):
        ask(create)

    create.assert_called_once()
