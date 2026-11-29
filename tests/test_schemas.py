
import pytest
from pydantic import ValidationError

from src.pr_agent.schemas import (
    FilePatch,
    FixResult,
    LineCommentItem,
    ReviewResult,
)


def test_line_comment_accepts_valid_finding():
    finding = LineCommentItem(
        path="src/example.py",
        line=10,
        severity="MAJOR",
        body="This condition can raise an exception.",
    )

    assert finding.path == "src/example.py"
    assert finding.line == 10
    assert finding.severity == "MAJOR"


@pytest.mark.parametrize("line", [0, -1])
def test_line_comment_rejects_invalid_line_numbers(line):
    with pytest.raises(ValidationError):
        LineCommentItem(
            path="src/example.py",
            line=line,
            severity="MAJOR",
            body="Invalid line.",
        )


@pytest.mark.parametrize("severity", ["LOW", "HIGH", "WARNING", ""])
def test_line_comment_rejects_invalid_severity(severity):
    with pytest.raises(ValidationError):
        LineCommentItem(
            path="src/example.py",
            line=1,
            severity=severity,
            body="Invalid severity.",
        )


def test_review_result_defaults_to_no_findings():
    review = ReviewResult(summary="No issues found.")

    assert review.approve is False
    assert review.comments == []


def test_review_result_accepts_findings():
    finding = LineCommentItem(
        path="src/example.py",
        line=5,
        severity="CRITICAL",
        body="Unsafe operation.",
    )

    review = ReviewResult(
        summary="One critical issue found.",
        approve=False,
        comments=[finding],
    )

    assert len(review.comments) == 1
    assert review.comments[0].severity == "CRITICAL"


def test_file_patch_accepts_valid_content():
    patch = FilePatch(
        path="src/example.py",
        new_content="def greet():\n    return 'hello'\n",
    )

    assert patch.path == "src/example.py"


def test_fix_result_accepts_valid_patches():
    result = FixResult(
        commit_message="Fix greeting validation",
        reply_summary="Added input validation.",
        file_patches=[
            FilePatch(
                path="src/example.py",
                new_content="def greet():\n    return 'hello'\n",
            )
        ],
    )

    assert len(result.file_patches) == 1


def test_fix_result_rejects_empty_patch_list():
    with pytest.raises(ValidationError):
        FixResult(
            commit_message="Fix issue",
            reply_summary="No changes.",
            file_patches=[],
        )


def test_fix_result_rejects_duplicate_paths():
    with pytest.raises(ValidationError):
        FixResult(
            commit_message="Fix issue",
            reply_summary="Updated files.",
            file_patches=[
                FilePatch(
                    path="src/example.py",
                    new_content="print('first')",
                ),
                FilePatch(
                    path="src/example.py",
                    new_content="print('second')",
                ),
            ],
        )
