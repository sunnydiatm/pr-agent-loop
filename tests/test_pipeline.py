
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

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
        reviewer_model="review-model",
        fixer_provider="ollama",
        max_threads_per_pass=5,
        fixer_test_command=("python", "-m", "pytest", "-q"),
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

    monkeypatch.setattr(pipeline, "is_fork_pr", lambda *args: False)
    monkeypatch.setattr(pipeline, "_wait_for_new_head", lambda *args: True)
    monkeypatch.setattr(pipeline, "get_pr_head", lambda *args: ("b", "sha"))
    monkeypatch.setattr(pipeline, "ensure_on_pr_commit", lambda *args: None)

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

    historical_assessment_mock = Mock(
        return_value={
            "head_branch": "feat/agent-pr-test",
            "head_sha": "abc123",
            "assessments": [],
        }
    )
    historical_resolution_mock = Mock(return_value=[])

    monkeypatch.setattr(
        pipeline,
        "assess_historical_threads",
        historical_assessment_mock,
    )
    monkeypatch.setattr(
        pipeline,
        "resolve_verified_threads",
        historical_resolution_mock,
    )

    pipeline.run_pr_loop(
        repo_path=Path("/tmp/fake-repo"),
        repo_full_name="owner/repo",
        pr_number=1,
        max_rounds=3,
    )

    review_mock.assert_called_once()
    fixer_mock.assert_not_called()
    historical_assessment_mock.assert_called_once_with(
        owner="owner",
        repo_name="repo",
        pr_number=1,
        provider="openrouter",
        model="review-model",
    )

    historical_resolution_mock.assert_not_called()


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


def test_pipeline_re_reviews_after_each_successful_fix_until_clean(
    monkeypatch,
    mock_settings,
    capsys,
):
    first_finding = LineCommentItem(
        path="src/example.py",
        line=10,
        severity="MAJOR",
        body="Validate the input before processing.",
    )

    second_finding = LineCommentItem(
        path="src/service.py",
        line=25,
        severity="CRITICAL",
        body="Handle the database exception.",
    )

    first_review = make_review(
        summary="First review found an input validation issue.",
        comments=[first_finding],
        head_sha="initial-sha",
    )

    second_review = make_review(
        summary="Second review found a database exception issue.",
        comments=[second_finding],
        head_sha="first-fix-sha",
    )

    final_review = make_review(
        summary="No actionable findings remain.",
        approve=True,
        comments=[],
        head_sha="second-fix-sha",
    )

    review_mock = Mock(
        side_effect=[
            first_review,
            second_review,
            final_review,
        ]
    )

    fixer_mock = Mock(side_effect=[1, 1])

    monkeypatch.setattr(pipeline, "run_review", review_mock)
    monkeypatch.setattr(pipeline, "run_fix_pass", fixer_mock)

    historical_assessment_mock = Mock(
        return_value={
            "head_branch": "feat/agent-pr-test",
            "head_sha": "second-fix-sha",
            "assessments": [],
        }
    )

    historical_resolution_mock = Mock(return_value=[])

    monkeypatch.setattr(
        pipeline,
        "assess_historical_threads",
        historical_assessment_mock,
    )
    monkeypatch.setattr(
        pipeline,
        "resolve_verified_threads",
        historical_resolution_mock,
    )

    pipeline.run_pr_loop(
        repo_path=Path("/tmp/fake-repo"),
        repo_full_name="owner/repo",
        pr_number=42,
        max_rounds=3,
        reviewer_model="review-model",
        fixer_model="fix-model",
    )

    # Three reviews: initial, after first fix, and after second fix.
    assert review_mock.call_count == 3

    # Two successful fix passes.
    assert fixer_mock.call_count == 2

    assert review_mock.call_args_list == [
        call(
            "owner/repo",
            42,
            "review-model",
            provider="openrouter",
            repo_path=Path("/tmp/fake-repo"),
        ),
        call(
            "owner/repo",
            42,
            "review-model",
            provider="openrouter",
            repo_path=Path("/tmp/fake-repo"),
        ),
        call(
            "owner/repo",
            42,
            "review-model",
            provider="openrouter",
            repo_path=Path("/tmp/fake-repo"),
        ),
    ]

    first_fix_kwargs = fixer_mock.call_args_list[0].kwargs
    second_fix_kwargs = fixer_mock.call_args_list[1].kwargs

    # The first fix must use findings from the first review only.
    assert first_fix_kwargs["findings"] == [first_finding]
    assert first_fix_kwargs["expected_head_sha"] == "initial-sha"

    # The second fix must use the newer review and newer commit SHA.
    assert second_fix_kwargs["findings"] == [second_finding]
    assert second_fix_kwargs["expected_head_sha"] == "first-fix-sha"

    # Both fixes must target the same PR branch and repository.
    for kwargs in [first_fix_kwargs, second_fix_kwargs]:
        assert kwargs["repo_path"] == Path("/tmp/fake-repo")
        assert kwargs["repo_full_name"] == "owner/repo"
        assert kwargs["pr_number"] == 42
        assert kwargs["expected_branch"] == "feat/agent-pr-test"
        assert kwargs["provider"] == "ollama"
        assert kwargs["max_threads_per_pass"] == 5

    output = capsys.readouterr().out
    assert output.count(
        "Verified 1 previously attempted finding(s) as fixed."
    ) == 2


def test_pipeline_stops_after_max_rounds_even_if_findings_remain(
    monkeypatch,
    mock_settings,
    capsys,
):
    first_finding = LineCommentItem(
        path="src/example.py",
        line=10,
        severity="MAJOR",
        body="Validate the input.",
    )

    second_finding = LineCommentItem(
        path="src/service.py",
        line=20,
        severity="MAJOR",
        body="Handle the exception.",
    )

    review_mock = Mock(
        side_effect=[
            make_review(
                summary="First issue.",
                comments=[first_finding],
                head_sha="initial-sha",
            ),
            make_review(
                summary="Another issue remains.",
                comments=[second_finding],
                head_sha="first-fix-sha",
            ),
        ]
    )

    fixer_mock = Mock(side_effect=[1, 1])

    monkeypatch.setattr(pipeline, "run_review", review_mock)
    monkeypatch.setattr(pipeline, "run_fix_pass", fixer_mock)

    pipeline.run_pr_loop(
        repo_path=Path("/tmp/fake-repo"),
        repo_full_name="owner/repo",
        pr_number=42,
        max_rounds=2,
    )

    # The pipeline must not start a third review.
    assert review_mock.call_count == 2

    # Both permitted rounds can perform a fix.
    assert fixer_mock.call_count == 2

    output = capsys.readouterr().out

    assert "Reached max rounds; human review is required." in output



def test_pipeline_skips_repeated_finding_but_fixes_new_finding(
    monkeypatch,
    mock_settings,
    capsys,
):
    repeated_finding_round_1 = LineCommentItem(
        path="src/example.py",
        line=10,
        severity="MAJOR",
        body="Validate the input before processing.",
    )

    # Same finding, but at a different line after the first fix.
    repeated_finding_round_2 = LineCommentItem(
        path="src/example.py",
        line=15,
        severity="MAJOR",
        body="Validate the input before processing.",
    )

    new_finding = LineCommentItem(
        path="src/service.py",
        line=25,
        severity="CRITICAL",
        body="Handle the database exception.",
    )

    review_mock = Mock(
        side_effect=[
            make_review(
                summary="First review.",
                comments=[repeated_finding_round_1],
                head_sha="initial-sha",
            ),
            make_review(
                summary="Repeated and new findings.",
                comments=[
                    repeated_finding_round_2,
                    new_finding,
                ],
                head_sha="first-fix-sha",
            ),
        ]
    )

    fixer_mock = Mock(side_effect=[1, 1])

    monkeypatch.setattr(pipeline, "run_review", review_mock)
    monkeypatch.setattr(pipeline, "run_fix_pass", fixer_mock)

    pipeline.run_pr_loop(
        repo_path=Path("/tmp/fake-repo"),
        repo_full_name="owner/repo",
        pr_number=42,
        max_rounds=2,
    )

    assert review_mock.call_count == 2
    assert fixer_mock.call_count == 2

    first_fix_kwargs = fixer_mock.call_args_list[0].kwargs
    second_fix_kwargs = fixer_mock.call_args_list[1].kwargs

    # Round 1 sends the original finding to the fixer.
    assert first_fix_kwargs["findings"] == [
        repeated_finding_round_1
    ]

    # Round 2 must exclude the repeated finding.
    assert second_fix_kwargs["findings"] == [new_finding]

    assert second_fix_kwargs["expected_head_sha"] == "first-fix-sha"

    output = capsys.readouterr().out

    assert "1 finding(s) reappeared" in output
    assert "require human review" in output


def test_pipeline_stops_when_only_repeated_findings_remain(
    monkeypatch,
    mock_settings,
    capsys,
):
    finding_round_1 = LineCommentItem(
        path="src/example.py",
        line=10,
        severity="MAJOR",
        body="Validate the input before processing.",
    )

    # Same finding at a different line.
    finding_round_2 = LineCommentItem(
        path="src/example.py",
        line=20,
        severity="MAJOR",
        body="Validate the input before processing.",
    )

    review_mock = Mock(
        side_effect=[
            make_review(
                summary="First review.",
                comments=[finding_round_1],
                head_sha="initial-sha",
            ),
            make_review(
                summary="The same issue remains.",
                comments=[finding_round_2],
                head_sha="first-fix-sha",
            ),
        ]
    )

    fixer_mock = Mock(return_value=1)

    monkeypatch.setattr(pipeline, "run_review", review_mock)
    monkeypatch.setattr(pipeline, "run_fix_pass", fixer_mock)

    pipeline.run_pr_loop(
        repo_path=Path("/tmp/fake-repo"),
        repo_full_name="owner/repo",
        pr_number=42,
        max_rounds=3,
    )

    # Two reviews: initial and after the first fix.
    assert review_mock.call_count == 2

    # The fixer must only run once.
    fixer_mock.assert_called_once()

    output = capsys.readouterr().out

    assert "1 finding(s) reappeared" in output
    assert "No new actionable findings remain" in output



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
        lambda: SimpleNamespace(max_rounds=4,
        fixer_test_command=("python", "-m", "pytest", "-q")),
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
        lambda: SimpleNamespace(max_rounds=4,
        fixer_test_command=("python", "-m", "pytest", "-q")),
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
        lambda: SimpleNamespace(max_rounds=4,
        fixer_test_command=("python", "-m", "pytest", "-q")),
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
        lambda: SimpleNamespace(max_rounds=3,
        fixer_test_command=("python", "-m", "pytest", "-q")),
    )

    monkeypatch.delenv("TEST_PR_NUMBER", raising=False)
    monkeypatch.delenv("TEST_REPO_FULL_NAME", raising=False)
    monkeypatch.delenv("TEST_REPO_PATH", raising=False)

    monkeypatch.setattr(sys, "argv", ["pr-agent"])

    with pytest.raises(SystemExit):
        pipeline.main()
