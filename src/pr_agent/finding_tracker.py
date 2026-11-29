
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from enum import Enum

from .schemas import LineCommentItem


class FindingStatus(str, Enum):
    NEW = "new"
    REPEATED = "repeated"
    FIX_ATTEMPTED = "fix_attempted"
    FIXED = "fixed"
    NEEDS_HUMAN = "needs_human"


def normalize_finding_body(body: str) -> str:
    """
    Normalize finding text for deterministic comparison.

    This intentionally performs conservative normalization.
    It does not attempt semantic similarity detection.
    """
    normalized = body.casefold()
    normalized = re.sub(r"\s+", " ", normalized)
    normalized = normalized.strip()
    normalized = re.sub(r"[.!?,;:]+$", "", normalized)

    return normalized


def finding_fingerprint(finding: LineCommentItem) -> str:
    """
    Generate a stable fingerprint for a finding.

    Line numbers are deliberately excluded because edits can
    move findings to different lines.
    """
    identity = (
        f"{finding.path.strip().casefold()}:"
        f"{normalize_finding_body(finding.body)}"
    )

    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


@dataclass
class FindingRecord:
    fingerprint: str
    path: str
    body: str
    severity: str
    first_seen_round: int
    last_seen_round: int
    occurrences: int = 1
    status: FindingStatus = FindingStatus.NEW
    attempted_rounds: list[int] = field(default_factory=list)


class FindingTracker:
    """
    Tracks findings across review rounds within one PR loop execution.

    This tracker is intentionally in-memory. Persistent tracking
    across separate executions can be added later.
    """

    def __init__(self) -> None:
        self._records: dict[str, FindingRecord] = {}

    def observe(
        self,
        findings: list[LineCommentItem],
        round_number: int,
    ) -> list[FindingRecord]:
        if round_number < 1:
            raise ValueError("round_number must be >= 1")

        observed: list[FindingRecord] = []

        for finding in findings:
            fingerprint = finding_fingerprint(finding)
            record = self._records.get(fingerprint)

            if record is None:
                record = FindingRecord(
                    fingerprint=fingerprint,
                    path=finding.path,
                    body=finding.body,
                    severity=finding.severity,
                    first_seen_round=round_number,
                    last_seen_round=round_number,
                )
                self._records[fingerprint] = record
            else:
                record.last_seen_round = round_number
                record.occurrences += 1

                if record.status == FindingStatus.NEW:
                    record.status = FindingStatus.REPEATED

            observed.append(record)

        return observed

    def mark_fix_attempted(
        self,
        findings: list[LineCommentItem],
        round_number: int,
    ) -> None:
        for finding in findings:
            fingerprint = finding_fingerprint(finding)
            record = self._records.get(fingerprint)

            if record is None:
                raise ValueError(
                    "Cannot mark a finding that has not been observed"
                )

            if round_number not in record.attempted_rounds:
                record.attempted_rounds.append(round_number)

            record.status = FindingStatus.FIX_ATTEMPTED

    def mark_needs_human(
        self,
        findings: list[LineCommentItem],
    ) -> None:
        for finding in findings:
            fingerprint = finding_fingerprint(finding)
            record = self._records.get(fingerprint)

            if record is None:
                raise ValueError(
                    "Cannot update a finding that has not been observed"
                )

            record.status = FindingStatus.NEEDS_HUMAN

    def get(self, finding: LineCommentItem) -> FindingRecord | None:
        return self._records.get(finding_fingerprint(finding))

    def records(self) -> list[FindingRecord]:
        return list(self._records.values())
