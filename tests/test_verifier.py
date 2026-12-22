
import json

import pytest

from pydantic import ValidationError

from src.pr_agent import verifier
from src.pr_agent.verifier import RawVerificationResponse
from src.pr_agent.schemas import (
    FindingVerificationResult,
    FindingVerdict,
    LineCommentItem,
)


@pytest.fixture
def candidates():
    return [
        LineCommentItem(
            path="src/example.py",
            line=10,
            severity="MAJOR",
            body="Potential incorrect type annotation.",
        ),
        LineCommentItem(
            path="src/example.py",
            line=20,
            severity="NIT",
            body="Potential unnecessary condition.",
        ),
    ]


def test_verify_findings_sends_all_candidates_in_one_call(
    monkeypatch,
    candidates,
):
    captured = {}

    def fake_generate_structured(**kwargs):
        captured.update(kwargs)
        return FindingVerificationResult(
            verdicts=[
                FindingVerdict(
                    finding_index=0,
                    verdict="INVALID",
                    reason="The implementation validates arbitrary inputs.",
                ),
                FindingVerdict(
                    finding_index=1,
                    verdict="VALID",
                    reason="The condition causes an incorrect result.",
                ),
            ]
        )

    monkeypatch.setattr(
        verifier,
        "generate_structured",
        fake_generate_structured,
    )

    source_files = {
        "src/example.py": "def example(value: object):\n    ..."
    }

    result = verifier.verify_findings(
        provider="openrouter",
        model="test-model",
        diff="@@ -1 +1 @@\n-old\n+new",
        source_files=source_files,
        candidates=candidates,
    )

    assert len(result.verdicts) == 2
    assert result.verdicts[0].verdict == "INVALID"
    assert result.verdicts[1].verdict == "VALID"

    assert captured["provider"] == "openrouter"
    assert captured["model"] == "test-model"
    assert captured["schema"] is RawVerificationResponse

    payload = json.loads(captured["user_prompt"])

    assert payload["pull_request_diff"] == "@@ -1 +1 @@\n-old\n+new"
    assert payload["source_files"] == source_files
    assert len(payload["candidate_findings"]) == 2
    assert payload["candidate_findings"][0]["finding_index"] == 0
    assert payload["candidate_findings"][1]["finding_index"] == 1


def test_verify_findings_rejects_incomplete_verdicts(
    monkeypatch,
    candidates,
):
    def fake_generate_structured(**kwargs):
        return FindingVerificationResult(
            verdicts=[
                FindingVerdict(
                    finding_index=0,
                    verdict="VALID",
                    reason="Supported by the source.",
                )
            ]
        )

    monkeypatch.setattr(
        verifier,
        "generate_structured",
        fake_generate_structured,
    )

    with pytest.raises(
        ValueError,
        match="exactly one verdict",
    ):
        verifier.verify_findings(
            provider="openrouter",
            model="test-model",
            diff="test diff",
            source_files={"src/example.py": "test source"},
            candidates=candidates,
        )


def test_verify_findings_skips_llm_when_no_candidates(monkeypatch):
    def unexpected_call(**kwargs):
        pytest.fail("LLM should not be called when there are no candidates")

    monkeypatch.setattr(
        verifier,
        "generate_structured",
        unexpected_call,
    )

    result = verifier.verify_findings(
        provider="openrouter",
        model="test-model",
        diff="test diff",
        source_files={},
        candidates=[],
    )

    assert result.verdicts == []



def test_verify_findings_rejects_duplicate_verdict_indexes(
    monkeypatch,
    candidates,
):
    def fake_generate_structured(**kwargs):
        return FindingVerificationResult(
            verdicts=[
                FindingVerdict(
                    finding_index=0,
                    verdict="VALID",
                    reason="First verdict.",
                ),
                FindingVerdict(
                    finding_index=0,
                    verdict="INVALID",
                    reason="Duplicate verdict.",
                ),
            ]
        )

    monkeypatch.setattr(
        verifier,
        "generate_structured",
        fake_generate_structured,
    )

    with pytest.raises(
        ValueError,
        match="duplicate indexes",
    ):
        verifier.verify_findings(
            provider="openrouter",
            model="test-model",
            diff="test diff",
            source_files={"src/example.py": "test source"},
            candidates=candidates,
        )



def test_verify_findings_normalizes_single_verdict(
    monkeypatch,
    candidates,
):
    def fake_generate_structured(**kwargs):
        return verifier.RawVerificationResponse.model_validate({
            "index": 0,
            "verdict": "VALID",
            "reason": "The implementation has a concrete defect.",
        })

    monkeypatch.setattr(
        verifier,
        "generate_structured",
        fake_generate_structured,
    )

    result = verifier.verify_findings(
        provider="openrouter",
        model="test-model",
        diff="test diff",
        source_files={"src/example.py": "test source"},
        candidates=candidates[:1],
    )

    assert len(result.verdicts) == 1
    assert result.verdicts[0].finding_index == 0
    assert result.verdicts[0].verdict == "VALID"



def test_verify_findings_rejects_single_verdict_for_multiple_candidates(
    monkeypatch,
    candidates,
):
    def fake_generate_structured(**kwargs):
        return verifier.RawVerificationResponse.model_validate({
            "index": 0,
            "verdict": "VALID",
            "reason": "Only one verdict was returned.",
        })

    monkeypatch.setattr(
        verifier,
        "generate_structured",
        fake_generate_structured,
    )

    with pytest.raises(ValidationError):
        verifier.verify_findings(
            provider="openrouter",
            model="test-model",
            diff="test diff",
            source_files={"src/example.py": "test source"},
            candidates=candidates,
        )



def test_verify_findings_rejects_unrecognized_response(
    monkeypatch,
    candidates,
):
    def fake_generate_structured(**kwargs):
        return verifier.RawVerificationResponse.model_validate({
            "results": [],
        })

    monkeypatch.setattr(
        verifier,
        "generate_structured",
        fake_generate_structured,
    )

    with pytest.raises(ValidationError):
        verifier.verify_findings(
            provider="openrouter",
            model="test-model",
            diff="test diff",
            source_files={"src/example.py": "test source"},
            candidates=candidates[:1],
        )



def test_verify_findings_normalizes_single_verdict_without_index(
    monkeypatch,
    candidates,
):
    def fake_generate_structured(**kwargs):
        return verifier.RawVerificationResponse.model_validate({
            "verdict": "VALID",
            "reason": "The implementation has a concrete defect.",
        })

    monkeypatch.setattr(
        verifier,
        "generate_structured",
        fake_generate_structured,
    )

    result = verifier.verify_findings(
        provider="openrouter",
        model="test-model",
        diff="test diff",
        source_files={"src/example.py": "test source"},
        candidates=candidates[:1],
    )

    assert len(result.verdicts) == 1
    assert result.verdicts[0].finding_index == 0
    assert result.verdicts[0].verdict == "VALID"

