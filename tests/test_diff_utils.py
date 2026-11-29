
import pytest

from src.pr_agent.utils.diff_utils import changed_right_side_lines


def test_returns_added_lines():
    patch = """\
@@ -1,2 +1,3 @@
 first
+new line
 second
"""

    assert changed_right_side_lines(patch) == {2}


def test_returns_multiple_added_lines():
    patch = """\
@@ -1,2 +1,4 @@
 first
+new line one
+new line two
 second
"""

    assert changed_right_side_lines(patch) == {2, 3}


def test_deleted_lines_are_not_returned():
    patch = """\
@@ -1,3 +1,2 @@
 first
-removed line
 second
"""

    assert changed_right_side_lines(patch) == set()


def test_handles_replacement_as_new_line():
    patch = """\
@@ -1,3 +1,3 @@
 first
-old line
+replacement line
 third
"""

    assert changed_right_side_lines(patch) == {2}


def test_handles_addition_after_deletion():
    patch = """\
@@ -1,3 +1,3 @@
 first
-removed line
+added line
 third
"""

    assert changed_right_side_lines(patch) == {2}


def test_handles_multiple_hunks():
    patch = """\
@@ -1,3 +1,4 @@
 first
+added near top
 second
 third
@@ -10,3 +11,4 @@
 tenth
+added near bottom
 eleventh
 twelfth
"""

    assert changed_right_side_lines(patch) == {2, 12}


def test_handles_hunk_without_explicit_line_counts():
    patch = """\
@@ -5 +5 @@
-old
+new
"""

    assert changed_right_side_lines(patch) == {5}


def test_ignores_file_headers_and_diff_metadata():
    patch = """\
diff --git a/example.py b/example.py
index abc123..def456 100644
--- a/example.py
+++ b/example.py
@@ -1,1 +1,2 @@
 existing
+added
"""

    assert changed_right_side_lines(patch) == {2}


def test_ignores_no_newline_marker():
    patch = """\
@@ -1,1 +1,1 @@
-old
+new
\\ No newline at end of file
"""

    assert changed_right_side_lines(patch) == {1}


@pytest.mark.parametrize(
    "patch",
    [
        "",
        "Some ordinary text",
        "diff --git a/file.py b/file.py",
        "@@ malformed hunk @@\n+added line",
    ],
)
def test_returns_empty_for_non_reviewable_patch(patch):
    assert changed_right_side_lines(patch) == set()


def test_handles_zero_length_old_hunk():
    patch = """\
@@ -0,0 +1,2 @@
+first line
+second line
"""

    assert changed_right_side_lines(patch) == {1, 2}
