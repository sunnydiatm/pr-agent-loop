
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.pr_agent import pipeline
from src.pr_agent.schemas import LineCommentItem, ReviewResult


def make_review(
    summary="Review completed",
    approve=False,
    comments=None,
    head_branch="feat/agent-pr-test",
    head_sha="abc123",
):
    review = ReviewResult(
        summary=summary,
        approve=approve,
        comments=comments or [],
    )

    review._head_branch = head_branch
    review._head_sha = head_sha

    return review


@pytest.fixture
def mock_settings(monkeypatch):
    settings = SimpleNamespace(
        reviewer_provider="openrouter",
        fixer_provider="ollama",
        max_threads_per_pass=5,
    )

    monkeypatch.setattr(
        pipeline.Settings,
        "from_env",
        lambda: settings,
    )
    monkeypatch.setattr(
        settings,
        "validate_for_runtime",
        lambda: None,
        raising=False,
    )

    return settings


def test_pipeline_stops_when_latest_review_has_no_findings(
    monkeypatch,
    mock_settings,
):
    review = make_review(
        summary="No actionable findings.",
        approve=True,
        comments=[],
    )

    review_mock = Mock(return_value=review)
    fixer_mock = Mock()

    monkeypatch.setattr(pipeline, "run_review", review_mock)
    monkeypatch.setattr(pipeline, "run_fix_pass", fixer_mock)

    pipeline.run_pr_loop(
        repo_path=Path("/tmp/fake-repo"),
        repo_full_name="owner/repo",
        pr_number=1,
        max_rounds=3,
    )

    review_mock.assert_called_once()
    fixer_mock.assert_not_called()


def test_pipeline_passes_latest_review_findings_and_metadata_to_fixer(
    monkeypatch,
    mock_settings,
):
    finding = LineCommentItem(
        path="src/example.py",
        line=10,
        severity="MAJOR",
        body="Validate the input before processing.",
    )

    review = make_review(
        summary="One issue found.",
        comments=[finding],
    )

    review_mock = Mock(return_value=review)
    fixer_mock = Mock(return_value=1)

    monkeypatch.setattr(pipeline, "run_review", review_mock)
    monkeypatch.setattr(pipeline, "run_fix_pass", fixer_mock)

    pipeline.run_pr_loop(
        repo_path=Path("/tmp/fake-repo"),
        repo_full_name="owner/repo",
        pr_number=1,
        max_rounds=1,
    )

    fixer_mock.assert_called_once()

    kwargs = fixer_mock.call_args.kwargs

    assert kwargs["findings"] == [finding]
    assert kwargs["repo_full_name"] == "owner/repo"
    assert kwargs["pr_number"] == 1
    assert kwargs["provider"] == "ollama"

    # Verify the exact reviewed PR version is passed to the fixer.
    assert kwargs["expected_branch"] == "feat/agent-pr-test"
    assert kwargs["expected_head_sha"] == "abc123"


def test_pipeline_rejects_review_without_pr_metadata(
    monkeypatch,
    mock_settings,
):
    finding = LineCommentItem(
        path="src/example.py",
        line=10,
        severity="MAJOR",
        body="Validate the input.",
    )

    review = make_review(
        comments=[finding],
        head_branch=None,
        head_sha=None,
    )

    review_mock = Mock(return_value=review)
    fixer_mock = Mock()

    monkeypatch.setattr(pipeline, "run_review", review_mock)
    monkeypatch.setattr(pipeline, "run_fix_pass", fixer_mock)

    with pytest.raises(
        RuntimeError,
        match="Review is missing PR head branch or commit SHA",
    ):
        pipeline.run_pr_loop(
            repo_path=Path("/tmp/fake-repo"),
            repo_full_name="owner/repo",
            pr_number=1,
            max_rounds=1,
        )

    fixer_mock.assert_not_called()


def test_pipeline_stops_when_fixer_makes_no_changes(
    monkeypatch,
    mock_settings,
):
    finding = LineCommentItem(
        path="src/example.py",
        line=10,
        severity="MAJOR",
        body="Validate the input.",
    )

    review_mock = Mock(
        return_value=make_review(
            summary="One issue found.",
            comments=[finding],
        )
    )

    fixer_mock = Mock(return_value=0)

    monkeypatch.setattr(pipeline, "run_review", review_mock)
    monkeypatch.setattr(pipeline, "run_fix_pass", fixer_mock)

    pipeline.run_pr_loop(
        repo_path=Path("/tmp/fake-repo"),
        repo_full_name="owner/repo",
        pr_number=1,
        max_rounds=3,
    )

    review_mock.assert_called_once()
    fixer_mock.assert_called_once()


def test_pipeline_rejects_zero_max_rounds():
    with pytest.raises(ValueError, match="max_rounds must be >= 1"):
        pipeline.run_pr_loop(
            repo_path=Path("/tmp/fake-repo"),
            repo_full_name="owner/repo",
            pr_number=1,
            max_rounds=0,
        )


def test_main_uses_environment_defaults(monkeypatch, tmp_path):
    captured = {}

    monkeypatch.setattr(pipeline, "load_dotenv", lambda: None)

    monkeypatch.setenv("TEST_PR_NUMBER", "42")
    monkeypatch.setenv("TEST_REPO_FULL_NAME", "owner/repo")
    monkeypatch.setenv("TEST_REPO_PATH", str(tmp_path))

    monkeypatch.setattr(
        pipeline.Settings,
        "from_env",
        lambda: SimpleNamespace(max_rounds=4),
    )

    def fake_run_pr_loop(*args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs

    monkeypatch.setattr(pipeline, "run_pr_loop", fake_run_pr_loop)
    monkeypatch.setattr(sys, "argv", ["pr-agent"])

    pipeline.main()

    args = captured["args"]

    assert args[0] == tmp_path.resolve()
    assert args[1] == "owner/repo"
    assert args[2] == 42
    assert args[3] == 4


def test_main_uses_command_line_overrides(monkeypatch, tmp_path):
    captured = {}

    monkeypatch.setattr(pipeline, "load_dotenv", lambda: None)

    monkeypatch.setattr(
        pipeline.Settings,
        "from_env",
        lambda: SimpleNamespace(max_rounds=4),
    )

    def fake_run_pr_loop(*args, **kwargs):
        captured["args"] = args

    monkeypatch.setattr(pipeline, "run_pr_loop", fake_run_pr_loop)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "pr-agent",
            "--repo", "other/repo",
            "--path", str(tmp_path),
            "--pr", "99",
            "--max-rounds", "2",
            "--reviewer-model", "review-model",
            "--fixer-model", "fix-model",
        ],
    )

    pipeline.main()

    args = captured["args"]

    assert args[1] == "other/repo"
    assert args[2] == 99
    assert args[3] == 2
    assert args[4] == "review-model"
    assert args[5] == "fix-model"


def test_main_rejects_zero_max_rounds(monkeypatch, tmp_path):
    monkeypatch.setattr(pipeline, "load_dotenv", lambda: None)

    monkeypatch.setattr(
        pipeline.Settings,
        "from_env",
        lambda: SimpleNamespace(max_rounds=4),
    )

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "pr-agent",
            "--repo", "owner/repo",
            "--path", str(tmp_path),
            "--pr", "42",
            "--max-rounds", "0",
        ],
    )

    monkeypatch.setattr(
        pipeline,
        "run_pr_loop",
        lambda *args, **kwargs: pytest.fail(
            "Pipeline should not run with zero rounds"
        ),
    )

    with pytest.raises(SystemExit) as exc_info:
        pipeline.main()

    assert exc_info.value.code == 2


def test_main_rejects_missing_required_configuration(monkeypatch):
    monkeypatch.setattr(pipeline, "load_dotenv", lambda: None)

    monkeypatch.setattr(
        pipeline.Settings,
        "from_env",
        lambda: SimpleNamespace(max_rounds=3),
    )

    monkeypatch.delenv("TEST_PR_NUMBER", raising=False)
    monkeypatch.delenv("TEST_REPO_FULL_NAME", raising=False)
    monkeypatch.delenv("TEST_REPO_PATH", raising=False)

    monkeypatch.setattr(sys, "argv", ["pr-agent"])

    with pytest.raises(SystemExit):
        pipeline.main()
