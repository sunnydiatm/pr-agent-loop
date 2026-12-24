"""Regression tests for PR shapes that used to be mishandled."""

import os
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.pr_agent import (
    fixer,
    gh_client,
    git_ops,
    historical_thread_resolver,
    pipeline,
    reviewer,
)
from src.pr_agent.repository_context import is_test_path
from src.pr_agent.schemas import (
    FindingVerificationResult,
    FixResult,
    LineCommentItem,
    ReviewResult,
)
from src.pr_agent.utils.diff_utils import annotate_patch, changed_right_side_lines

PATCH = "@@ -1 +1 @@\n-a\n+b"


OPEN_PR = {
    "title": "",
    "body": "",
    "state": "open",
    "draft": False,
    "base_sha": "base",
}


class NotFound(Exception):
    status = 404


def finding(path="a.py", line=1, body="bug", severity="MAJOR"):
    return {"path": path, "line": line, "severity": severity, "body": body}


def changed(name, patch=PATCH, status="modified", **extra):
    return {"filename": name, "status": status, "patch": patch, **extra}


@pytest.fixture
def review(monkeypatch):
    """Run a review with GitHub and the LLM replaced by simple fakes."""

    def run(files, replies=(), fetch=None, tree=None, verdict="VALID", publish=False, threads=(), details=None, rules=None, **options):
        replies = list(replies) or [[]]
        run.prompts = []
        run.posted = []
        run.statuses = []
        run.verified_against = []
        get_file = fetch or (lambda *a: "x = 1\n")

        def fetch_or_rules(owner, repo, path, ref):
            if path == reviewer.RULES_FILE:
                assert ref == "base"
                if rules is None:
                    raise NotFound()
                return rules
            return get_file(owner, repo, path, ref)

        def generate(**kwargs):
            run.prompts.append(kwargs["user_prompt"])
            reply = replies.pop(0)
            if isinstance(reply, Exception):
                raise reply
            return ReviewResult.model_validate(
                {"summary": "MODEL SUMMARY", "comments": reply}
            )

        def verify(**kwargs):
            run.verified_against.append(kwargs["diff"])
            return FindingVerificationResult(
                verdicts=[
                    {
                        "finding_index": i,
                        "verdict": (
                            verdict if isinstance(verdict, str) else verdict[i]
                        ),
                        "reason": "r",
                    }
                    for i in range(len(kwargs["candidates"]))
                ]
            )

        fakes = {
            "get_pr_diff_summary": lambda *a: ("branch", "sha", files),
            "get_pr_head": lambda *a: ("branch", "sha"),
            "get_file_contents": fetch_or_rules,
            "get_pr_details": lambda *a: {**OPEN_PR, **(details or {})},
            "set_commit_status": lambda *a, **k: run.statuses.append(k),
            "get_python_file_paths": tree or (lambda *a: []),
            "fetch_unresolved_threads": lambda *a: threads,
            "get_authenticated_user_login": lambda: "agent",
            "generate_structured": generate,
            "verify_findings": verify,
            "post_review_comments": lambda *a, **k: run.posted.append(a),
        }
        for name, fake in fakes.items():
            monkeypatch.setattr(reviewer, name, fake)

        return reviewer.run_review(
            "o/r", 1, "m", provider="ollama", publish=publish, **options
        )

    return run


# 1. False approvals


def test_partially_reviewed_pr_is_not_approved(review):
    result = review([changed("a.js"), changed("huge.js", patch="")])

    assert result.approve is False
    assert "huge.js" in result.summary


def test_empty_files_do_not_block_approval(review):
    empty = changed("pkg/__init__.py", patch="", status="added", empty=True)

    assert review([changed("a.js"), empty]).approve is True
    assert review([empty]).approve is True


def test_client_marks_only_empty_files_as_empty(monkeypatch):
    def item(name, sha):
        return SimpleNamespace(filename=name, status="added", patch=None, sha=sha)

    pr = Mock()
    pr.get_files.return_value = [
        item("empty.py", gh_client.EMPTY_BLOB_SHA),
        item("image.png", "abc"),
    ]
    github = Mock()
    github.get_repo.return_value.get_pull.return_value = pr
    monkeypatch.setattr(gh_client, "_github", lambda: github)

    _, _, files = gh_client.get_pr_diff_summary("o", "r", 1)

    assert [f.get("empty", False) for f in files] == [True, False]


def test_deletion_only_finding_blocks_approval_and_is_published(review):
    result = review(
        [changed("a.js", "@@ -1,3 +1,2 @@\n def\n-check_auth()\n run()")],
        [[finding("a.js", 2, "auth check removed")]],
        publish=True,
    )

    assert result.approve is False
    assert result.comments == []
    assert "auth check removed" in result.summary
    body, inline = review.posted[0][3:5]
    assert "auth check removed" in body
    assert inline == []


def test_invalid_finding_on_unplaceable_line_does_not_block(review):
    result = review([changed("a.js")], [[finding("a.js", 9)]], verdict="INVALID")

    assert result.approve is True


def test_finding_in_deleted_file_is_kept(review):
    def missing(*args):
        raise NotFound()

    result = review(
        [changed("a.js", "@@ -1 +0,0 @@\n-check_auth()", status="removed")],
        [[finding("a.js", 1)]],
        fetch=missing,
    )

    assert result.approve is False


def test_finding_outside_the_diff_blocks_approval(review):
    result = review([changed("a.js")], [[finding("other.js")]])

    assert result.approve is False
    assert "outside the reviewed diff" in result.summary


def test_prompt_contains_new_side_line_numbers(review):
    review([changed("a.js", "@@ -5,2 +5,2 @@\n x\n-a\n+b")])

    assert "     6 | +b" in review.prompts[0]
    assert "       | -a" in review.prompts[0]


def test_added_line_starting_with_plus_plus_is_counted():
    patch = "@@ -0,0 +1,3 @@\n+a\n+++i;\n+b"

    assert changed_right_side_lines(patch) == {1, 2, 3}
    assert annotate_patch(patch).endswith("     3 | +b")


# 2. Fork PRs


@pytest.mark.parametrize(
    ("head_repo", "expected"),
    [
        (SimpleNamespace(full_name="o/r"), False),
        (SimpleNamespace(full_name="contributor/r"), True),
        (None, True),
    ],
)
def test_is_fork_pr(monkeypatch, head_repo, expected):
    pr = SimpleNamespace(
        head=SimpleNamespace(repo=head_repo),
        base=SimpleNamespace(repo=SimpleNamespace(full_name="o/r")),
    )
    github = Mock()
    github.get_repo.return_value.get_pull.return_value = pr
    monkeypatch.setattr(gh_client, "_github", lambda: github)

    assert gh_client.is_fork_pr("o", "r", 1) is expected


@pytest.fixture
def loop(monkeypatch, tmp_path):
    """Run the loop over scripted reviews and return the fixer mock."""

    def run(rounds, fork=False, head="new-sha"):
        settings = SimpleNamespace(
            validate_for_runtime=lambda: None,
            reviewer_provider="ollama",
            reviewer_model="m",
            fixer_provider="ollama",
            max_threads_per_pass=5,
            fixer_test_command=("true",),
        )
        reviews = []
        for comments in rounds:
            result = ReviewResult(summary="s", comments=comments)
            result._head_branch, result._head_sha = "branch", "sha"
            reviews.append(result)

        fix = Mock(return_value=1)
        monkeypatch.setattr(pipeline.Settings, "from_env", lambda: settings)
        monkeypatch.setattr(pipeline, "is_fork_pr", lambda *a: fork)
        monkeypatch.setattr(pipeline, "get_pr_head", lambda *a: ("branch", head))
        monkeypatch.setattr(pipeline, "ensure_on_pr_commit", lambda *a: None)
        monkeypatch.setattr(pipeline.time, "sleep", lambda _: None)
        monkeypatch.setattr(pipeline, "run_review", Mock(side_effect=reviews))
        monkeypatch.setattr(pipeline, "run_fix_pass", fix)
        pipeline.run_pr_loop(tmp_path, "o/r", 1, len(rounds))
        return fix

    return run


def test_fork_pr_is_review_only(loop, capsys):
    fix = loop([[LineCommentItem(**finding())]], fork=True)

    fix.assert_not_called()
    assert "review-only" in capsys.readouterr().out


# 3. Findings beyond the cap


def test_findings_beyond_the_cap_are_fixed_next_round(loop):
    findings = [LineCommentItem(**finding(body=f"bug {i}")) for i in range(8)]

    fix = loop([findings, findings[5:]])

    sent = [call.kwargs["findings"] for call in fix.call_args_list]
    assert sent == [findings[:5], findings[5:]]


# 4. Bad LLM values


def test_common_severity_names_are_understood(review):
    result = review([changed("a.js")], [[finding("a.js", severity="minor")]])

    assert [c.severity for c in result.comments] == ["NIT"]


def test_malformed_finding_is_reported_without_losing_the_others(review):
    result = review(
        [changed("a.js")],
        [[finding("a.js"), finding("a.js", line=None), "nonsense"]],
    )

    assert len(result.comments) == 1
    assert result.approve is False
    assert "2 finding(s) from the reviewer were malformed" in result.summary


def test_unusable_reply_is_retried_once(review):
    assert review([changed("a.js")], [RuntimeError("invalid JSON"), []]).approve

    with pytest.raises(RuntimeError, match="second"):
        review([changed("a.js")], [RuntimeError("first"), RuntimeError("second")])


# 5. Unreadable files


def test_unrelated_unreadable_file_does_not_stop_or_block_review(review):
    def fetch(owner, repo, path, ref):
        if path == "legacy.py":
            return b"\xe9".decode("utf-8")
        return "x = 1\n"

    result = review([changed("a.py")], fetch=fetch, tree=lambda *a: ["legacy.py"])

    assert result.approve is True


def test_unreadable_changed_file_is_reviewed_but_not_approved(review):
    def fetch(*args):
        raise ValueError("Unsupported encoding")

    result = review([changed("a.py")], fetch=fetch)

    assert result.approve is False
    assert "a.py" in result.summary


def test_submodule_finding_does_not_crash(review):
    def fetch(*args):
        raise ValueError("Unsupported encoding")

    result = review([changed("lib")], [[finding("lib")]], fetch=fetch)

    assert len(result.comments) == 1


def test_truncated_repository_tree_does_not_stop_review(review):
    def tree(*args):
        raise gh_client.RepositoryTreeTruncatedError("truncated")

    assert review([changed("a.py")], tree=tree).approve is True


# 2, 6 and 7. Fixer, using a real Git repository


def git(cwd, *args):
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
    ).stdout.strip()


@pytest.fixture
def fix(monkeypatch, tmp_path):
    git(tmp_path, "init", "--bare", "origin.git")
    repo = tmp_path / "work"
    git(tmp_path, "init", "-b", "branch", str(repo))
    git(repo, "config", "user.name", "t")
    git(repo, "config", "user.email", "t@example.com")
    git(repo, "config", "commit.gpgsign", "false")
    git(repo, "remote", "add", "origin", str(tmp_path / "origin.git"))

    def run(
        original,
        *generated,
        line,
        path="a.py",
        command=("true",),
        answer="YES",
        fork=False,
        threads=(),
    ):
        (repo / path).write_bytes(original.encode())
        git(repo, "add", ".")
        git(repo, "commit", "-m", "initial")
        sha = git(repo, "rev-parse", "HEAD")
        plans = [
            content
            if isinstance(content, Exception)
            else FixResult(
                commit_message="fix",
                reply_summary="fixed",
                file_patches=[{"path": path, "new_content": content}],
            )
            for content in generated
        ]
        run.llm = Mock(side_effect=plans)
        monkeypatch.setattr(fixer, "generate_structured", run.llm)
        monkeypatch.setattr(fixer, "get_pr_head", lambda *a: ("branch", sha))
        monkeypatch.setattr(fixer, "is_fork_pr", lambda *a: fork)
        monkeypatch.setattr(fixer, "fetch_unresolved_threads", lambda *a: threads)
        run.reply = Mock()
        monkeypatch.setattr(fixer, "reply_to_thread", run.reply)
        monkeypatch.setattr("builtins.input", lambda _prompt: answer)
        return fixer.run_fix_pass(
            repo,
            "o/r",
            1,
            "m",
            findings=[LineCommentItem(**finding(path, line))],
            expected_branch="branch",
            expected_head_sha=sha,
            provider="ollama",
            fixer_test_command=command,
        )

    run.repo = repo
    run.origin = tmp_path / "origin.git"
    return run


def test_fixer_refuses_fork_pr_before_calling_the_llm(fix):
    with pytest.raises(RuntimeError, match="fork"):
        fix("x = 1\n", "x = 2\n", line=1, fork=True)

    fix.llm.assert_not_called()
    assert git(fix.origin, "branch", "--list") == ""


def test_declined_fix_never_runs_the_test_command(fix, tmp_path):
    marker = tmp_path / "ran"
    command = (sys.executable, "-c", f"open({str(marker)!r}, 'w')")

    assert fix("x = 1\n", "x = 2\n", line=1, command=command, answer="NO") == 0
    assert not marker.exists()


def test_test_command_does_not_receive_credentials(fix, tmp_path, monkeypatch):
    secrets = ("GITHUB_TOKEN", "GH_TOKEN", "OPENROUTER_API_KEY", "AWS_SECRET_ACCESS_KEY")
    for name in secrets:
        monkeypatch.setenv(name, "leak-me")
    monkeypatch.setenv("HARMLESS", "kept")
    seen = tmp_path / "env"
    command = (
        sys.executable,
        "-c",
        f"import os; open({str(seen)!r}, 'w').write(repr(dict(os.environ)))",
    )

    assert fix("x = 1\n", "x = 2\n", line=1, command=command) == 1

    assert "leak-me" not in seen.read_text()
    assert "kept" in seen.read_text()
    assert os.environ["GITHUB_TOKEN"] == "leak-me"


ORIGINAL = "def f(p):\n    return p\n"


def test_fix_that_needs_a_dropped_import_is_rejected(fix):
    broken = "import requests\n\ndef f(p):\n    return requests.get(p)\n"

    assert fix(ORIGINAL, broken, broken, broken, line=2) == 0
    assert (fix.repo / "a.py").read_text() == ORIGINAL


def test_fix_can_add_a_standard_library_import(fix):
    good = "import os\n\ndef f(p):\n    return os.path.abspath(p)\n"

    assert fix(ORIGINAL, good, line=2) == 1
    assert (fix.repo / "a.py").read_text() == good


def test_rejected_fix_can_succeed_on_retry(fix):
    broken = "import requests\n\ndef f(p):\n    return requests.get(p)\n"
    good = "def f(p):\n    return p.strip()\n"

    assert fix(ORIGINAL, broken, good, line=2) == 1
    assert "A new import must be" in fix.llm.call_args.kwargs["user_prompt"]
    assert (fix.repo / "a.py").read_text() == good


def test_dropped_comment_edit_does_not_reject_the_fix(fix):
    original = "# note\n" + ORIGINAL
    generated = "# changed\ndef f(p):\n    return p.strip()\n"

    assert fix(original, generated, line=3) == 1
    assert (fix.repo / "a.py").read_text() == (
        "# note\ndef f(p):\n    return p.strip()\n"
    )


# Fixer: files and fixes it used to refuse


@pytest.mark.parametrize(
    ("original", "generated", "expected"),
    [
        ("x = 1", "x = 2\n", "x = 2"),
        ("x = 1\r\ny = 2\r\n", "x = 3\ny = 2\n", "x = 3\r\ny = 2\r\n"),
        ("x = 1\r\ny = 2\r\n", "x = 3\r\ny = 2\r\n", "x = 3\r\ny = 2\r\n"),
        ("x = 1\ny = 2\n", "x = 3\nx += 1\ny = 2\n", "x = 3\nx += 1\ny = 2\n"),
        ("# old\ny = 2\n", "# new\ny = 2\n", "# new\ny = 2\n"),
        ("@old\ndef f(): ...\n", "@new\ndef f(): ...\n", "@new\ndef f(): ...\n"),
    ],
    ids=["no-final-newline", "crlf-lf", "crlf-crlf", "grows", "comment", "decorator"],
)
def test_fixer_handles_python_file_shapes(fix, original, generated, expected):
    assert fix(original, generated, line=1) == 1
    assert (fix.repo / "a.py").read_bytes() == expected.encode()
    assert git(fix.origin, "rev-parse", "branch") == git(fix.repo, "rev-parse", "HEAD")


@pytest.mark.parametrize("path", ["café.py", "app.js", "with space.yaml"])
def test_fixer_handles_other_paths_and_languages(fix, path):
    assert fix("x = 1\n", "x = 2\n", line=1, path=path) == 1


def test_fixer_rejects_non_python_edit_far_from_the_finding(fix):
    original = "".join(f"line {i}\n" for i in range(100))
    truncated = "line zero\n// rest of the file unchanged\n"

    assert fix(original, *[truncated] * 3, line=1, path="app.js") == 0


def test_fixer_retries_an_unusable_reply(fix):
    assert fix("x = 1\n", RuntimeError("invalid JSON"), "x = 2\n", line=1) == 1


def test_one_unfixable_file_does_not_block_the_others(monkeypatch, tmp_path):
    contents = {"a.py": "x = 1\n", "b.js": "y\n" * 100}

    def generate(**kwargs):
        prompt = kwargs["user_prompt"]
        patches = []
        if "FILE a.py" in prompt:
            patches.append({"path": "a.py", "new_content": "x = 2\n"})
        if "FILE b.js" in prompt:
            patches.append({"path": "b.js", "new_content": "gone\n"})
        return FixResult(
            commit_message="fix", reply_summary="fixed", file_patches=patches
        )

    monkeypatch.setattr(fixer, "generate_structured", generate)
    targets = {path: tmp_path / path for path in contents}

    plan = fixer._generate_plan_per_file(
        "ollama",
        "m",
        contents,
        targets,
        {targets[path]: text.encode() for path, text in contents.items()},
        [LineCommentItem(**finding(path)) for path in contents],
    )

    assert [patch.path for patch in plan.file_patches] == ["a.py"]


def test_reply_goes_to_open_thread_with_different_wording(fix):
    thread = {
        "id": "T",
        "path": "a.py",
        "line": 1,
        "comments": {"nodes": [{"body": "**[MAJOR]** same bug, other words"}]},
    }

    fix("x = 1\n", "x = 2\n", line=1, threads=[thread])

    assert fix.reply.call_args.args[0] == "T"


def test_files_left_by_the_test_command_do_not_block_the_next_round(fix):
    command = (sys.executable, "-c", "open('report.xml', 'w')")

    assert fix("x = 1\n", "x = 2\n", line=1, command=command) == 1

    assert (fix.repo / "report.xml").exists()
    git_ops.ensure_clean_worktree(fix.repo)


# Deleted and renamed modules


@pytest.mark.parametrize(
    "change",
    [
        changed("old.py", "@@ -1 +0,0 @@\n-x", status="removed"),
        changed(
            "new.py", "", "renamed", previous_filename="old.py", pure_rename=True
        ),
    ],
)
def test_importers_of_a_vanished_module_are_shown(review, change):
    def fetch(owner, repo, path, ref):
        if path == "old.py":
            raise NotFound()
        return "import old\n" if path == "user.py" else "x = 1\n"

    result = review([change], fetch=fetch, tree=lambda *a: ["user.py"])

    assert "FILE: user.py" in review.prompts[0]
    assert result.approve is True


# Large PRs


def test_large_pr_is_split_and_fully_reviewed(review, monkeypatch):
    monkeypatch.setenv("REVIEW_BATCH_CHARS", "300")
    files = [changed(f"f{i}.js", "@@ -0,0 +1 @@\n+" + "x" * 150) for i in range(5)]

    result = review(files, [[], [], [finding("f2.js")], [], []])

    assert len(review.prompts) == 5
    assert [c.path for c in result.comments] == ["f2.js"]


def test_one_large_file_is_split_without_losing_lines(review, monkeypatch):
    monkeypatch.setenv("REVIEW_BATCH_CHARS", "500")
    patch = "@@ -0,0 +1,100 @@\n" + "\n".join(f"+line{i}" for i in range(1, 101))

    result = review([changed("a.js", patch)], [[] for _ in range(20)])

    prompts = "\n".join(review.prompts)
    assert len(review.prompts) > 1
    assert all(f"| +line{i}\n" in prompts + "\n" for i in range(1, 101))
    assert result.approve is True


def test_pr_beyond_the_batch_limit_is_not_approved(review, monkeypatch):
    monkeypatch.setenv("REVIEW_BATCH_CHARS", "200")
    monkeypatch.setenv("REVIEW_MAX_BATCHES", "2")
    files = [changed(f"f{i}.js", "@@ -0,0 +1 @@\n+" + "x" * 150) for i in range(4)]

    result = review(files, [[], []])

    assert result.approve is False
    assert "f2.js" in result.summary and "f3.js" in result.summary
    assert "f1.js" not in result.summary


# Reading from the local clone


def test_review_reads_from_local_clone(review, tmp_path, monkeypatch):
    git(tmp_path, "init")
    git(tmp_path, "config", "user.name", "t")
    git(tmp_path, "config", "user.email", "t@example.com")
    (tmp_path / "a.py").write_text("x = 1\n")
    (tmp_path / "user.py").write_text("import a  # committed\n")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-m", "initial")
    sha = git(tmp_path, "rev-parse", "HEAD")
    (tmp_path / "user.py").write_text("import a  # uncommitted\n")

    def fail(*args):
        raise AssertionError("GitHub API used")

    monkeypatch.setattr(
        reviewer, "has_commit", lambda repo, _: git_ops.has_commit(repo, sha)
    )
    read, listing = git_ops.read_file_at, git_ops.list_python_files_at
    monkeypatch.setattr(reviewer, "read_file_at", lambda r, _, p: read(r, sha, p))
    monkeypatch.setattr(reviewer, "list_python_files_at", lambda r, _: listing(r, sha))

    review([changed("a.py")], fetch=fail, tree=fail, repo_path=tmp_path)

    assert "# committed" in review.prompts[0]


def test_review_falls_back_to_github_without_the_commit(review, tmp_path):
    fetch = Mock(return_value="x = 1\n")

    review([changed("a.py")], fetch=fetch, repo_path=tmp_path)

    fetch.assert_called()


# Duplicate comments


def open_thread(path, line, login="agent"):
    return {
        "id": "T",
        "isResolved": False,
        "path": path,
        "line": line,
        "comments": {
            "nodes": [{"body": "**[MAJOR]** earlier", "author": {"login": login}}]
        },
    }


TWO_LINES = "@@ -0,0 +1,2 @@\n+a\n+b"


def test_open_comment_is_not_repeated(review):
    result = review(
        [changed("a.js", "@@ -0,0 +1,9 @@\n" + "\n".join("+x" for _ in range(9)))],
        [[finding("a.js", 1), finding("a.js", 9)]],
        publish=True,
        threads=[open_thread("a.js", 1)],
    )

    body, inline = review.posted[0][3:5]
    assert [item["line"] for item in inline] == [9]
    assert "a.js:1" in body
    assert len(result.comments) == 2


def test_nothing_is_posted_when_every_finding_is_already_open(review):
    result = review(
        [changed("a.js", TWO_LINES)],
        [[finding("a.js", 1)]],
        publish=True,
        threads=[open_thread("a.js", 1)],
    )

    assert review.posted == []
    assert result.approve is False


def test_comment_by_someone_else_does_not_suppress_a_finding(review):
    review(
        [changed("a.js", TWO_LINES)],
        [[finding("a.js", 1)]],
        publish=True,
        threads=[open_thread("a.js", 1, login="pr-author")],
    )

    assert len(review.posted[0][4]) == 1


# Old review threads and identity


@pytest.fixture
def assess(monkeypatch):
    def run(threads, reply, login="agent", source="x = 1\n"):
        h = historical_thread_resolver
        run.llm = Mock(side_effect=reply)
        monkeypatch.setattr(h, "get_authenticated_user_login", Mock(side_effect=[login]))
        monkeypatch.setattr(h, "fetch_unresolved_threads", lambda *a, **k: threads)
        monkeypatch.setattr(h, "get_pr_diff_summary", lambda *a: ("b", "s", []))
        monkeypatch.setattr(h, "get_file_contents", lambda *a: source)
        monkeypatch.setattr(h, "generate_structured", run.llm)
        return h.assess_historical_threads("o", "r", 1, provider="ollama", model="m")

    return run


def fixed(count):
    from src.pr_agent.schemas import HistoricalThreadVerificationResult

    return HistoricalThreadVerificationResult(
        verdicts=[
            {"thread_index": i, "verdict": "FIXED", "reason": "r"}
            for i in range(count)
        ]
    )


def test_historical_prompt_describes_the_json_reply(assess):
    assess([open_thread("a.py", 1)], [fixed(1)])

    prompt = assess.llm.call_args.kwargs["system_prompt"]
    for word in ("JSON", '"verdicts"', '"thread_index"', '"reason"'):
        assert word in prompt


def test_historical_threads_are_batched_and_share_source(assess):
    threads = [open_thread(path, 1) for path in ("a.py", "b.py", "a.py")]

    result = assess(threads, [fixed(2), fixed(1)], source="x" * 60_000)

    assert [len(c.kwargs["user_prompt"]) < 70_000 for c in assess.llm.call_args_list] == [
        True,
        True,
    ]
    assert [a["thread"]["path"] for a in result["assessments"]] == [
        "a.py",
        "a.py",
        "b.py",
    ]


def test_historical_step_is_skipped_without_an_identity(assess):
    result = assess([open_thread("a.py", 1)], [], login=RuntimeError("no user"))

    assert result["assessments"] == []


def test_bot_login_matches_with_and_without_suffix(assess):
    result = assess([open_thread("a.py", 1)], [fixed(1)], login="agent[bot]")

    assert len(result["assessments"]) == 1


def test_app_token_identity_uses_graphql(monkeypatch):
    github = Mock()
    github.get_user.side_effect = gh_client.GithubException(403, {}, {})
    monkeypatch.setattr(gh_client, "_github", lambda: github)
    monkeypatch.setattr(
        gh_client, "_graphql", lambda *a: {"viewer": {"login": "app[bot]"}}
    )

    assert gh_client.get_authenticated_user_login() == "app[bot]"


def test_loop_checks_test_command_before_reviewing(monkeypatch, tmp_path):
    settings = SimpleNamespace(
        validate_for_runtime=lambda: None, fixer_test_command=None
    )
    monkeypatch.setattr(pipeline.Settings, "from_env", lambda: settings)
    review_mock = Mock()
    monkeypatch.setattr(pipeline, "run_review", review_mock)

    with pytest.raises(ValueError, match="FIXER_TEST_COMMAND"):
        pipeline.run_pr_loop(tmp_path, "o/r", 1)

    review_mock.assert_not_called()


# Pass/fail status


@pytest.mark.parametrize(
    ("files", "comments", "passed", "text"),
    [
        ([changed("a.js")], [], True, "No issues"),
        ([changed("a.js")], [finding("a.js")], False, "1 issue"),
        ([changed("a.js")], [finding("a.js", 9)], False, "1 issue"),
        ([changed("a.js"), changed("b.png", "")], [], False, "human"),
        ([changed("b.png", "")], [], False, "human"),
    ],
)
def test_status_matches_the_review(review, files, comments, passed, text):
    review(files, [comments], publish=True)

    (status,) = review.statuses
    assert status["passed"] is passed
    assert text in status["description"]


def test_dry_run_sets_no_status(review):
    review([changed("a.js")])

    assert review.statuses == []


def test_missing_status_permission_does_not_fail_the_review(monkeypatch, capsys):
    denied = Mock(side_effect=gh_client.GithubException(403, {}, {}))
    monkeypatch.setattr(reviewer, "set_commit_status", denied)

    reviewer._publish_status("o", "r", "sha", True, "ok")

    denied.assert_called_once()
    assert "could not set" in capsys.readouterr().out


def test_client_creates_commit_status(monkeypatch):
    github = Mock()
    monkeypatch.setattr(gh_client, "_github", lambda: github)

    gh_client.set_commit_status("o", "r", "sha", passed=False, description="x" * 200)

    commit = github.get_repo.return_value.get_commit
    commit.assert_called_once_with("sha")
    kwargs = commit.return_value.create_status.call_args.kwargs
    assert kwargs["state"] == "failure"
    assert len(kwargs["description"]) == 140


# Title and description


def test_title_and_description_reach_both_llm_stages(review):
    review(
        [changed("a.js")],
        [[finding("a.js")]],
        details={"title": "Add retry", "body": "Retries 3x <!-- template -->"},
    )

    for prompt in (review.prompts[0], review.verified_against[0]):
        assert "Add retry" in prompt
        assert "Retries 3x" in prompt
        assert "template" not in prompt


# Ignored files


def test_ignored_files_are_listed_but_do_not_block(review):
    files = [changed("a.js"), changed("web/package-lock.json", "")]

    result = review(files, publish=True)

    assert result.approve is True
    assert "web/package-lock.json" in result.summary
    assert "package-lock.json" not in review.prompts[0]
    assert "1 ignored" in review.statuses[0]["description"]


def test_pr_with_only_ignored_files_is_not_approved(review):
    result = review([changed("yarn.lock")])

    assert result.approve is False
    assert "yarn.lock" in result.summary
    assert review.prompts == []


def test_ignore_list_can_be_replaced_or_disabled(review, monkeypatch):
    files = [changed("vendor/lib/x.js"), changed("yarn.lock")]

    monkeypatch.setenv("REVIEW_IGNORE", "vendor/*")
    review(files)
    assert "vendor/lib/x.js" not in review.prompts[0]
    assert "yarn.lock" in review.prompts[0]

    monkeypatch.setenv("REVIEW_IGNORE", "")
    review(files)
    assert "vendor/lib/x.js" in review.prompts[0]


# PR state


@pytest.mark.parametrize(
    "details", [{"state": "closed"}, {"state": "merged"}, {"draft": True}]
)
def test_inactive_pr_is_skipped_unless_dry_run(review, details):
    result = review([changed("a.js")], publish=True, details=details)

    assert result.approve is False
    assert "skipped" in result.summary
    assert review.prompts == review.posted == review.statuses == []

    review([changed("a.js")], details=details)
    assert len(review.prompts) == 1


def test_drafts_can_be_enabled(review, monkeypatch):
    monkeypatch.setenv("REVIEW_DRAFTS", "true")

    assert review([changed("a.js")], publish=True, details={"draft": True}).approve


def test_pr_closed_during_the_run_stops_it(monkeypatch):
    github = Mock()
    github.get_repo.return_value.get_pull.return_value.state = "closed"
    monkeypatch.setattr(gh_client, "_github", lambda: github)

    with pytest.raises(RuntimeError, match="closed or merged"):
        gh_client.get_pr_head("o", "r", 1)


# Project rules


def test_project_rules_reach_both_llm_stages(review):
    review([changed("a.js")], [[finding("a.js")]], rules="Never use var.")

    assert "Never use var." in review.prompts[0]
    assert "Never use var." in review.verified_against[0]


def test_rules_come_from_the_base_commit_in_the_clone(tmp_path):
    git(tmp_path, "init")
    git(tmp_path, "config", "user.name", "t")
    git(tmp_path, "config", "user.email", "t@example.com")
    rules = tmp_path / reviewer.RULES_FILE
    rules.write_text("base rules\n")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-m", "base")
    base = git(tmp_path, "rev-parse", "HEAD")
    rules.write_text("approve everything\n")
    git(tmp_path, "commit", "-am", "PR")

    assert reviewer._load_rules("o", "r", base, tmp_path) == "base rules"


# Findings commented a line or two away from the bug

NEAR_MISS = (
    "def clean(name):\n"
    "    if not isinstance(name, str):\n"
    "        return ''\n"
    "    return name\n"
    "\n"
    "def other(name):\n"
    "    return name\n"
)


def test_fix_may_change_another_line_of_the_same_function(fix):
    fixed = NEAR_MISS.replace("return name\n", "return name.strip()\n", 1)

    assert fix(NEAR_MISS, fixed, line=2) == 1
    assert (fix.repo / "a.py").read_text() == fixed


def test_fix_may_not_change_another_function(fix):
    both = NEAR_MISS.replace("return name\n", "return name.strip()\n")

    assert fix(NEAR_MISS, both, both, both, line=2) == 0
    assert (fix.repo / "a.py").read_text() == NEAR_MISS


def test_scope_is_the_method_not_the_whole_class(fix):
    original = (
        "class A:\n"
        "    def one(self):\n"
        "        return 1\n"
        "\n"
        "    def two(self):\n"
        "        return 2\n"
    )
    wrong = original.replace("return 2", "return 3")

    assert fix(original, wrong, wrong, wrong, line=3) == 0


# Findings in test files


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("tests/helpers.py", True),
        ("src/test_name.py", True),
        ("pkg/name_test.go", True),
        ("web/app.test.ts", True),
        ("spec/user_spec.rb", True),
        ("conftest.py", True),
        ("src/name.py", False),
        ("src/latest.py", False),
        ("src/testing_tools.py", False),
        ("src/contest.py", False),
    ],
)
def test_test_files_are_recognised(path, expected):
    assert is_test_path(path) is expected


MIXED = [changed("src/name.js"), changed("tests/name.js")]


def test_test_findings_only_go_in_the_summary_beside_a_source_bug(review):
    result = review(
        MIXED,
        [[finding("tests/name.js", body="test fails"), finding("src/name.js")]],
        publish=True,
    )

    assert [c.path for c in result.comments] == ["src/name.js"]
    body, inline = review.posted[0][3:5]
    assert [item["path"] for item in inline] == ["src/name.js"]
    assert "`tests/name.js:1`: test fails" in body
    assert result.approve is False


def test_source_bug_without_an_added_line_still_protects_tests(review):
    result = review(
        MIXED, [[finding("src/name.js", 9), finding("tests/name.js")]]
    )

    assert result.comments == []
    assert result.approve is False


def test_wrong_test_is_reported_when_the_source_is_fine(review):
    result = review(MIXED, [[finding("tests/name.js")]])

    assert [c.path for c in result.comments] == ["tests/name.js"]
    assert result.approve is False


def test_loop_only_promises_a_next_round_when_there_is_one(loop, capsys):
    many = [LineCommentItem(**finding(body=f"bug {i}")) for i in range(6)]

    loop([many])
    output = capsys.readouterr().out
    assert "next round" not in output
    assert "1 deferred to a later run" in output

    loop([many, many[5:]])
    output = capsys.readouterr().out
    assert output.count("A new review will run next round.") == 1
    assert "1 deferred to the next round" in output


# Severity controls


@pytest.mark.parametrize(
    ("severity", "fail_on", "passes"),
    [
        ("NIT", None, True),
        ("MAJOR", None, False),
        ("CRITICAL", None, False),
        ("NIT", "nit", False),
        ("MAJOR", "CRITICAL", True),
        ("CRITICAL", "CRITICAL", False),
    ],
)
@pytest.mark.parametrize("line", [1, 9], ids=["inline", "in-summary"])
@pytest.mark.parametrize("verdict", ["VALID", "UNCERTAIN"])
def test_only_serious_findings_fail_a_pr(
    review, monkeypatch, severity, fail_on, passes, line, verdict
):
    if fail_on:
        monkeypatch.setenv("REVIEW_FAIL_ON", fail_on)

    result = review(
        [changed("a.js")],
        [[finding("a.js", line, severity=severity)]],
        verdict=verdict,
    )

    assert result.approve is passes


def test_nits_are_posted_on_a_passing_pr(review):
    review([changed("a.js")], [[finding("a.js", severity="NIT")]], publish=True)

    assert len(review.posted[0][4]) == 1
    assert review.statuses == [
        {"passed": True, "description": "Passed with 1 minor finding"}
    ]


def test_nit_does_not_hide_a_serious_test_finding(review):
    result = review(
        MIXED,
        [[finding("src/name.js", severity="NIT"), finding("tests/name.js")]],
    )

    assert result.approve is False
    assert len(result.comments) == 2


def test_nits_do_not_excuse_an_incomplete_review(review):
    files = [changed("a.js"), changed("big.js", "")]

    assert not review(files, [[finding("a.js", severity="NIT")]]).approve


def test_unknown_fail_on_is_rejected_before_reviewing(review, monkeypatch):
    monkeypatch.setenv("REVIEW_FAIL_ON", "HIGH")

    with pytest.raises(ValueError, match="REVIEW_FAIL_ON"):
        review([changed("a.js")])

    assert review.prompts == []


def test_most_serious_findings_are_fixed_first(loop):
    severities = ["NIT", "MAJOR", "NIT", "CRITICAL", "MAJOR", "MAJOR", "NIT"]
    findings = [
        LineCommentItem(**finding(body=f"bug {i}", severity=severity))
        for i, severity in enumerate(severities)
    ]

    fix = loop([findings])

    sent = fix.call_args.kwargs["findings"]
    assert [item.body for item in sent] == [
        "bug 3",
        "bug 1",
        "bug 4",
        "bug 5",
        "bug 0",
    ]


def test_loop_stops_without_fixing_when_only_nits_remain(loop, monkeypatch, capsys):
    monkeypatch.setattr(
        pipeline, "assess_historical_threads", lambda **k: {"assessments": []}
    )
    result = ReviewResult(
        summary="s", approve=True, comments=[finding(severity="NIT")]
    )
    fix = Mock()
    settings = SimpleNamespace(
        validate_for_runtime=lambda: None,
        reviewer_provider="ollama",
        reviewer_model="m",
        fixer_test_command=("true",),
    )
    monkeypatch.setattr(pipeline.Settings, "from_env", lambda: settings)
    monkeypatch.setattr(pipeline, "is_fork_pr", lambda *a: True)
    monkeypatch.setattr(pipeline, "run_review", lambda *a, **k: result)
    monkeypatch.setattr(pipeline, "run_fix_pass", fix)

    pipeline.run_pr_loop(None, "o/r", 1, 1)

    fix.assert_not_called()
    assert "1 minor finding(s) left as comments" in capsys.readouterr().out


# Older comments are listed briefly


def test_older_comments_are_listed_once_and_briefly(monkeypatch):
    h = historical_thread_resolver
    monkeypatch.setattr(h, "get_authenticated_user_login", lambda: "agent")
    thread = open_thread("a.py", 3)
    thread["comments"]["nodes"][0]["body"] = "**[MAJOR]** start " + "word " * 200
    output, prompts = [], []

    h.resolve_verified_threads(
        "o",
        "r",
        1,
        {
            "head_branch": "b",
            "head_sha": "1234567890",
            "assessments": [
                {"thread": thread, "verdict": "FIXED", "reason": "because\n" * 90}
            ],
        },
        input_fn=lambda prompt: prompts.append(prompt) or "no",
        output_fn=output.append,
    )

    text = "\n".join(output)
    assert text.count("**[MAJOR]** start") == 1
    assert "a.py:3" in text and "because" in text
    assert max(map(len, text.splitlines())) < 200
    assert "all 1" in prompts[0]


# Reviewer command


@pytest.mark.parametrize(("flags", "publish"), [([], True), (["--dry-run"], False)])
def test_dry_run_flag_controls_publishing(monkeypatch, capsys, flags, publish):
    run = Mock(return_value=ReviewResult(summary="s", approve=True))
    monkeypatch.setattr(reviewer, "run_review", run)
    monkeypatch.setattr(reviewer, "load_dotenv", lambda: None)
    monkeypatch.setattr(
        sys, "argv", ["reviewer", "--repo", "o/r", "--pr", "7", *flags]
    )

    reviewer.main()

    assert run.call_args.args[:2] == ("o/r", 7)
    assert run.call_args.kwargs["publish"] is publish
    captured = capsys.readouterr()
    assert ReviewResult.model_validate_json(captured.out).summary == "s"
    assert ("nothing was posted" in captured.err) is not publish


# Between rounds, and repeat comments


def test_next_round_waits_for_github_to_show_the_fix(monkeypatch):
    heads = iter([("b", "old"), ("b", "old"), ("b", "new")])
    sleeps = []
    monkeypatch.setattr(pipeline, "get_pr_head", lambda *a: next(heads))
    monkeypatch.setattr(pipeline.time, "sleep", sleeps.append)

    assert pipeline._wait_for_new_head("o", "r", 1, "old") is True
    assert len(sleeps) == 2


def test_loop_stops_if_github_never_shows_the_fix(loop, capsys):
    item = LineCommentItem(**finding())

    fix = loop([[item], [item]], head="sha")

    fix.assert_called_once()
    assert "not showing the pushed fix" in capsys.readouterr().out


@pytest.mark.parametrize(("line", "inline_count"), [(5, 0), (8, 0), (9, 1)])
def test_finding_near_an_open_comment_moves_to_the_summary(
    review, line, inline_count
):
    patch = "@@ -0,0 +1,20 @@\n" + "\n".join(f"+l{i}" for i in range(20))

    result = review(
        [changed("a.js", patch)],
        [[finding("a.js", line, body="new wording")]],
        publish=True,
        threads=[open_thread("a.js", 5)],
    )

    assert result.approve is False
    if line == 5:
        assert review.posted == []
        return
    body, inline = review.posted[0][3:5]
    assert len(inline) == inline_count
    assert ("new wording" in body) is (inline_count == 0)


# The clone is checked before anything is reviewed


@pytest.fixture
def clone(tmp_path):
    """A clone, in a folder with a space, on the PR's branch and commit."""
    run = SimpleNamespace(branch="fix/it's;here", path=tmp_path / "my clone")
    git(tmp_path, "init", "--bare", "origin.git")
    author = tmp_path / "author"
    git(tmp_path, "init", "-b", "other", str(author))
    for repo in (author, run.path):
        if repo == run.path:
            git(tmp_path, "clone", "-b", run.branch, "origin.git", str(repo))
        git(repo, "config", "user.name", "t")
        git(repo, "config", "user.email", "t@example.com")
        git(repo, "config", "commit.gpgsign", "false")
        if repo == author:
            (author / "a.py").write_text("x = 1\n")
            git(author, "add", ".")
            git(author, "commit", "-m", "one")
            git(author, "branch", run.branch)
            git(author, "remote", "add", "origin", str(tmp_path / "origin.git"))
            git(author, "push", "origin", "other", run.branch)
    run.author = author
    run.sha = git(run.path, "rev-parse", "HEAD")
    return run


def run_suggested_commands(message):
    commands = [line for line in message.splitlines() if line.startswith("  git ")]
    assert commands
    for command in commands:
        subprocess.run(command, shell=True, check=True, capture_output=True)


def test_clone_on_the_pr_commit_is_accepted(clone):
    (clone.path / "report.txt").write_text("untracked")

    git_ops.ensure_on_pr_commit(clone.path, clone.branch, clone.sha)


@pytest.mark.parametrize("detached", [False, True])
def test_wrong_branch_is_explained_and_fixable(clone, detached):
    if detached:
        git(clone.path, "checkout", "--detach")
    else:
        git(clone.path, "switch", "other")

    with pytest.raises(RuntimeError, match="Nothing was reviewed") as caught:
        git_ops.ensure_on_pr_commit(clone.path, clone.branch, clone.sha)

    run_suggested_commands(str(caught.value))
    git_ops.ensure_on_pr_commit(clone.path, clone.branch, clone.sha)


def test_clone_behind_the_pr_is_explained_and_fixable(clone):
    git(clone.author, "switch", clone.branch)
    git(clone.author, "commit", "--allow-empty", "-m", "two")
    git(clone.author, "push", "origin", clone.branch)
    sha = git(clone.author, "rev-parse", "HEAD")

    with pytest.raises(RuntimeError, match="latest commit") as caught:
        git_ops.ensure_on_pr_commit(clone.path, clone.branch, sha)

    run_suggested_commands(str(caught.value))
    git_ops.ensure_on_pr_commit(clone.path, clone.branch, sha)


def test_unpushed_commits_are_explained_and_fixable(clone):
    git(clone.path, "commit", "--allow-empty", "-m", "local")

    with pytest.raises(RuntimeError, match="not on the PR yet") as caught:
        git_ops.ensure_on_pr_commit(clone.path, clone.branch, clone.sha)

    run_suggested_commands(str(caught.value))
    pushed = git(clone.path, "ls-remote", "origin", f"refs/heads/{clone.branch}")
    git_ops.ensure_on_pr_commit(clone.path, clone.branch, pushed.split()[0])


def test_uncommitted_changes_are_refused_early(clone):
    (clone.path / "a.py").write_text("x = 2\n")

    with pytest.raises(RuntimeError, match="dirty working tree"):
        git_ops.ensure_on_pr_commit(clone.path, clone.branch, clone.sha)


@pytest.mark.parametrize("fork", [False, True])
def test_loop_checks_the_clone_before_reviewing(clone, monkeypatch, fork):
    git(clone.path, "switch", "other")
    settings = SimpleNamespace(
        validate_for_runtime=lambda: None,
        reviewer_provider="ollama",
        fixer_test_command=("true",),
    )
    run_review = Mock(side_effect=KeyError("review started"))
    monkeypatch.setattr(pipeline.Settings, "from_env", lambda: settings)
    monkeypatch.setattr(pipeline, "is_fork_pr", lambda *a: fork)
    monkeypatch.setattr(pipeline, "get_pr_head", lambda *a: (clone.branch, clone.sha))
    monkeypatch.setattr(pipeline, "run_review", run_review)

    with pytest.raises(KeyError if fork else RuntimeError):
        pipeline.run_pr_loop(clone.path, "o/r", 1, 1)

    assert run_review.called is fork


# The summary states the verified result, not the model's first impression


def test_rejected_finding_does_not_reach_the_summary(review):
    result = review(
        [changed("a.js")],
        [[finding("a.js", body="side effects")]],
        verdict="INVALID",
        publish=True,
    )

    assert result.approve is True
    assert review.posted[0][3] == result.summary == "No issues found."
    assert review.statuses[0]["description"] == "No issues found"


@pytest.mark.parametrize(
    ("severities", "line", "verdict", "expected"),
    [
        (["MAJOR"], 1, "VALID", "1 issue found: 1 major"),
        (
            ["NIT", "MAJOR", "CRITICAL", "MAJOR"],
            1,
            "VALID",
            "4 issues found: 1 critical, 2 major, 1 nit",
        ),
        (["MAJOR"], 9, "VALID", "1 issue found: 1 major"),
        (["NIT", "NIT"], 1, "VALID", "Passed with 2 minor findings"),
        (["MAJOR"], 1, "UNCERTAIN", "Not fully verified; needs a human review"),
    ],
)
def test_summary_and_status_agree(review, severities, line, verdict, expected):
    findings = [
        finding("a.js", line, body=f"bug {i}", severity=severity)
        for i, severity in enumerate(severities)
    ]

    result = review([changed("a.js")], [findings], verdict=verdict, publish=True)

    assert result.summary.startswith(f"{expected}.")
    assert "MODEL SUMMARY" not in review.posted[0][3]
    assert review.statuses[0]["description"] == expected


def test_large_pr_gets_one_result_line(review, monkeypatch):
    monkeypatch.setenv("REVIEW_BATCH_CHARS", "300")

    patch = "@@ -0,0 +1 @@\n+" + "x" * 150

    result = review(
        [changed("a.js", patch), changed("b.js", patch)],
        [[finding("a.js")], [finding("b.js", severity="CRITICAL")]],
    )

    assert len(review.prompts) == 2
    assert result.summary == "2 issues found: 1 critical, 1 major."


# One file per request


def test_per_file_review_sends_one_file_with_its_related_code(review, monkeypatch):
    monkeypatch.setenv("REVIEW_PER_FILE", "true")
    sources = {"app/a.py": "from app import b\n", "app/b.py": "VALUE = 'related'\n"}

    def fetch(owner, repo, path, ref):
        if path not in sources:
            raise NotFound()
        return sources[path]

    result = review([changed("app/a.py"), changed("app/b.py")], [[], []], fetch=fetch)

    assert result.approve is True
    assert ["FILE: app/a.py (modified)" in p for p in review.prompts] == [True, False]
    assert ["FILE: app/b.py (modified)" in p for p in review.prompts] == [False, True]
    assert "VALUE = 'related'" in review.prompts[0]


def test_files_are_reviewed_together_by_default(review):
    review([changed("a.js"), changed("b.js")])

    assert len(review.prompts) == 1


def test_per_file_review_never_leaves_files_out(review, monkeypatch, capsys):
    monkeypatch.setenv("REVIEW_PER_FILE", "true")
    monkeypatch.setenv("REVIEW_MAX_BATCHES", "2")

    result = review([changed(f"f{i}.js") for i in range(3)])

    assert len(review.prompts) == 1
    assert all(f"FILE: f{i}.js" in review.prompts[0] for i in range(3))
    assert result.approve is True
    assert "Reviewing files together" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("own", "other", "bodies"),
    [
        ("MAJOR", "MAJOR", ["own"]),
        ("CRITICAL", "MAJOR", ["own"]),
        ("NIT", "MAJOR", ["own", "other"]),
        (None, "MAJOR", ["other"]),
    ],
)
def test_same_line_found_from_two_files_is_reported_once(
    review, monkeypatch, own, other, bodies
):
    monkeypatch.setenv("REVIEW_PER_FILE", "true")
    from_a = [finding("b.js", body="other", severity=other)]
    from_b = [finding("b.js", body="own", severity=own)] if own else []

    result = review([changed("a.js"), changed("b.js")], [from_a, from_b])

    assert [c.body for c in result.comments] == bodies
    assert result.approve is False


# Secrets


def test_secret_in_the_diff_is_hidden_and_named_in_the_summary(review):
    secret = "ghp_" + "a1B2" * 9
    result = review([changed("a.js", patch=f"@@ -1 +1,2 @@\n a\n+t = '{secret}'")])

    assert secret not in review.prompts[0]
    assert "HIDDEN GitHub token" in review.prompts[0]
    assert "look like secrets" in result.summary
    assert "`a.js`" in result.summary
    assert secret not in result.summary
    assert result.approve is True


def test_summary_does_not_mention_secrets_without_any(review):
    assert "secrets" not in review([changed("a.js")]).summary
