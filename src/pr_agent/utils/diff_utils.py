from __future__ import annotations

import re


_HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def changed_right_side_lines(patch: str) -> set[int]:
    """Return line numbers present on the new/right side of a unified diff."""
    valid: set[int] = set()
    old_line = new_line = 0
    in_hunk = False
    for raw in patch.splitlines():
        match = _HUNK.match(raw)
        if match:
            new_line = int(match.group(3))
            in_hunk = True
            continue
        if not in_hunk or raw.startswith(("diff ", "index ", "---", "+++")):
            continue
        if raw.startswith("\\"):
            continue
        if raw.startswith("+"):
            valid.add(new_line)
            new_line += 1
        elif raw.startswith("-"):
            old_line += 1
        elif raw.startswith(" "):
            old_line += 1
            new_line += 1
    return valid
