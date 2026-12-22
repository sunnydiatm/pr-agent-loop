from __future__ import annotations

import re
from collections.abc import Iterator


_HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def _walk(patch: str) -> Iterator[tuple[str, int | None]]:
    """Yield each patch line with its new-side line number, if it has one."""
    new_line = 0
    in_hunk = False
    for raw in patch.split("\n"):
        match = _HUNK.match(raw)
        if match:
            new_line = int(match.group(3))
            in_hunk = True
            yield raw, None
        elif raw.startswith("diff "):
            in_hunk = False
            yield raw, None
        elif in_hunk and raw.startswith(("+", " ")):
            # Inside a hunk only the first character is a marker, so an added
            # "++i;" (shown as "+++i;") is content rather than a file header.
            yield raw, new_line
            new_line += 1
        else:
            yield raw, None


def changed_right_side_lines(patch: str) -> set[int]:
    """Return line numbers added on the new/right side of a unified diff."""
    return {
        number
        for raw, number in _walk(patch)
        if number is not None and raw.startswith("+")
    }


def annotate_patch(patch: str) -> str:
    """Prefix each patch line with its new-side line number, blank if none."""
    return "\n".join(
        f"{'' if number is None else number:>6} | {raw}"
        for raw, number in _walk(patch)
    )
