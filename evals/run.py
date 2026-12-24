"""Measure review quality on a fixed set of small, made-up pull requests.

Runs the real review, with the real LLM, but reads the pull requests from
evals/cases instead of GitHub. Nothing is posted.
"""

from __future__ import annotations

import argparse
import contextlib
import difflib
import io
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from unittest.mock import patch

from dotenv import load_dotenv

from pr_agent import reviewer
from pr_agent.cli import readable_errors
from pr_agent.repository_context import is_source_file
from pr_agent.schemas import ReviewResult

CASES = Path(__file__).parent / "cases"

# How far from the bug a finding may be and still count as finding it.
NEAR_LINES = 5


class MissingFile(Exception):
    status = 404


@dataclass
class Case:
    name: str
    title: str
    description: str
    before: dict[str, str]
    after: dict[str, str]
    bugs: list[dict[str, str]]
    files: list[dict[str, Any]] = field(init=False)

    def __post_init__(self) -> None:
        # "after" only has files that change, so one missing there is unchanged.
        self.head = {**self.before, **self.after}
        self.files = [
            {
                "filename": path,
                "status": "modified" if path in self.before else "added",
                "patch": _patch(self.before.get(path, ""), text),
            }
            for path, text in sorted(self.after.items())
        ]

    def bug_line(self, bug: dict[str, str]) -> int:
        lines = self.head[bug["path"]].splitlines()
        matches = [n for n, line in enumerate(lines, 1) if bug["near"] in line]
        if len(matches) != 1:
            raise ValueError(f"{self.name}: {bug['near']!r} must match one line")
        return matches[0]


def _patch(before: str, after: str) -> str:
    """Return a patch in GitHub's format, which has no file header."""
    lines = difflib.unified_diff(
        before.splitlines(), after.splitlines(), lineterm=""
    )
    return "\n".join(list(lines)[2:])


def _read(folder: Path) -> dict[str, str]:
    return {
        path.relative_to(folder).as_posix(): path.read_text(encoding="utf-8")
        for path in sorted(folder.rglob("*"))
        if path.is_file()
    }


def load_cases(names: list[str] | None = None) -> list[Case]:
    found = {path.parent.name: path for path in sorted(CASES.glob("*/case.json"))}
    unknown = set(names or []) - found.keys()
    if unknown:
        raise ValueError(
            f"Unknown case: {', '.join(sorted(unknown))}. "
            f"Choose from: {', '.join(found)}"
        )
    return [
        Case(
            name=name,
            before=_read(path.parent / "before"),
            after=_read(path.parent / "after"),
            **json.loads(path.read_text(encoding="utf-8")),
        )
        for name, path in found.items()
        if not names or name in names
    ]


def review_case(case: Case, provider: str | None, model: str | None) -> ReviewResult:
    """Run a whole review of a case, with GitHub replaced by its files."""

    def read(owner: str, repo: str, path: str, ref: str) -> str:
        if ref != "head" or path not in case.head:
            raise MissingFile(path)
        return case.head[path]

    fakes = {
        "get_pr_details": lambda *args: {
            "title": case.title,
            "body": case.description,
            "state": "open",
            "draft": False,
            "base_sha": "base",
        },
        "get_pr_diff_summary": lambda *args: ("eval", "head", case.files),
        "get_file_contents": read,
        "get_source_file_paths": lambda *args: [
            path for path in case.head if is_source_file(path)
        ],
        # Every run must be a full review.
        "find_passed_commit": lambda *args: None,
    }
    with patch.multiple(reviewer, **fakes):
        return reviewer.run_review(
            "evals/cases", 1, model, provider=provider, publish=False
        )


@dataclass
class Score:
    found: int
    missed: int
    other: int
    correct: bool


def score(case: Case, result: ReviewResult) -> Score:
    """Compare a review with the bugs that the case is known to have.

    `other` counts findings that match no known bug. They are wrong on a clean
    case, and need reading on the others, which may have smaller problems.
    """
    bugs = [(bug["path"], case.bug_line(bug)) for bug in case.bugs]

    def near(comment: Any, bug: tuple[str, int]) -> bool:
        return comment.path == bug[0] and abs(comment.line - bug[1]) <= NEAR_LINES

    found = sum(
        any(near(comment, bug) for comment in result.comments)
        # Findings on lines that were not added are only in the summary.
        or f"`{bug[0]}` (near line" in result.summary
        for bug in bugs
    )
    return Score(
        found=found,
        missed=len(bugs) - found,
        other=sum(
            not any(near(comment, bug) for bug in bugs)
            for comment in result.comments
        ),
        # A PR with a bug must not pass, and a clean one must.
        correct=result.approve is not bool(bugs),
    )


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="*", help="only run these cases")
    parser.add_argument("--runs", type=int, default=1, help="reviews per case")
    parser.add_argument("--provider")
    parser.add_argument("--model")
    parser.add_argument("--json", type=Path, help="save every review to a file")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be >= 1")

    cases = load_cases(args.cases)
    saved = []
    totals = Score(0, 0, 0, True)
    correct = clean = clean_other = 0

    print(f"{'case':<24}{'bugs found':>12}{'other':>8}{'right result':>14}")
    for case in cases:
        scores = []
        for run in range(1, args.runs + 1):
            print(f"{case.name}: run {run}/{args.runs}", file=sys.stderr)
            # The review's own progress would break up the table.
            with contextlib.redirect_stdout(io.StringIO()):
                result = review_case(case, args.provider, args.model)
            scores.append(score(case, result))
            saved.append(
                {
                    "case": case.name,
                    "run": run,
                    "score": vars(scores[-1]),
                    "review": result.model_dump(),
                }
            )
            if args.json:
                # After every run, so that a rate limit does not lose them.
                args.json.write_text(json.dumps(saved, indent=2) + "\n")

        found = sum(item.found for item in scores)
        bugs = found + sum(item.missed for item in scores)
        other = sum(item.other for item in scores)
        right = sum(item.correct for item in scores)
        totals.found += found
        totals.missed += bugs - found
        totals.other += other
        correct += right
        if not case.bugs:
            clean += len(scores)
            clean_other += other
        bugs_text = f"{found}/{bugs}" if bugs else "clean"
        print(
            f"{case.name:<24}{bugs_text:>12}{other:>8}"
            f"{f'{right}/{len(scores)}':>14}",
            flush=True,
        )

    print(
        f"\nFound {totals.found} of {totals.found + totals.missed} known bugs. "
        f"{correct} of {len(saved)} reviews passed or failed as they should."
    )
    if clean:
        print(f"{clean_other} wrong finding(s) in {clean} review(s) of clean PRs.")


if __name__ == "__main__":
    with readable_errors():
        main()
