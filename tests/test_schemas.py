
import pytest
from pydantic import ValidationError

from src.pr_agent.schemas import (
    FilePatch,
    FindingVerdict,
    FindingVerificationResult,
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

def test_finding_verification_accepts_valid_verdicts():
    result = FindingVerificationResult(
        verdicts=[
            FindingVerdict(
                finding_index=0,
                verdict="VALID",
                reason="The code demonstrates the reported defect.",
            ),
            FindingVerdict(
                finding_index=1,
                verdict="INVALID",
                reason="The implementation handles this case.",
            ),
        ]
    )

    result.validate_for_candidates(2)


def test_finding_verification_rejects_duplicate_indexes():
    with pytest.raises(ValidationError):
        FindingVerificationResult(
            verdicts=[
                FindingVerdict(
                    finding_index=0,
                    verdict="VALID",
                    reason="Supported.",
                ),
                FindingVerdict(
                    finding_index=0,
                    verdict="INVALID",
                    reason="Contradicted.",
                ),
            ]
        )


def test_finding_verification_rejects_missing_verdict():
    result = FindingVerificationResult(
        verdicts=[
            FindingVerdict(
                finding_index=0,
                verdict="VALID",
                reason="Supported.",
            )
        ]
    )

    with pytest.raises(ValueError, match="exactly one verdict"):
        result.validate_for_candidates(2)


def test_finding_verification_rejects_unexpected_index():
    result = FindingVerificationResult(
        verdicts=[
            FindingVerdict(
                finding_index=2,
                verdict="VALID",
                reason="Supported.",
            )
        ]
    )

    with pytest.raises(ValueError, match="exactly one verdict"):
        result.validate_for_candidates(1)

def test_finding_verification_rejects_wrong_top_level_field():
    with pytest.raises(ValidationError):
        FindingVerificationResult.model_validate(
            {
                "findings": [
                    {
                        "index": 0,
                        "verdict": "VALID",
                        "reason": "Supported.",
                    }
                ]
            }
        )


def test_finding_verdict_rejects_unexpected_fields():
    with pytest.raises(ValidationError):
        FindingVerdict.model_validate(
            {
                "finding_index": 0,
                "verdict": "VALID",
                "reason": "Supported.",
                "extra_field": "unexpected",
            }
        )
