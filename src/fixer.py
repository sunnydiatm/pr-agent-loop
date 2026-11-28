import ast
import os
import py_compile
import re
import subprocess
import textwrap
from pathlib import Path

from .gh_client import fetch_unresolved_threads, reply_to_thread, resolve_review_thread
from .git_ops import run_git
from .llm_client import generate_structured
from .schemas import FixResult

FIXER_SYSTEM = """
You are a pragmatic software engineer fixing pull request review feedback.
Given unresolved PR review threads and current file contents, return ONLY a JSON object
matching this exact structure:
{
  "commit_message": "short imperative git commit message",
  "reply_summary": "concise explanation of what was fixed",
  "file_patches": [
    {
      "path": "relative/file/path.py",
      "new_content": "complete updated file contents as a single string"
    }
  ]
}

Rules:
- Always use the keys "path" and "new_content" inside each item of "file_patches".
- Never use "file_path", "filename", "patch", "changes", "diff", or line-by-line hunk operations.
- "new_content" must contain the ENTIRE updated file from first line to last line, never a partial snippet or diff hunk.
- Preserve valid syntax, indentation, and control flow (such as matching if/else blocks and function definitions).
- Make minimal, targeted changes to address the review feedback without reformatting unrelated code.
- Only include files in "file_patches" that directly need updates to address the review feedback.
- Do not wrap the JSON in markdown code fences or return a JSON schema.
"""

_DOCSTRING_HEADERS = (
    "args:",
    "arguments:",
    "returns:",
    "return:",
    "raises:",
    "yields:",
    "example:",
    "examples:",
    "note:",
    "notes:",
)


def _normalize_new_content(raw_content: str) -> str:
    """Clean stray leading newlines/indentation on line 1 before dedenting."""
    cleaned = raw_content.lstrip("\r\n")
    lines = cleaned.splitlines()
    if lines and lines[0].startswith((" ", "\t")):
        lines[0] = lines[0].lstrip(" \t")
        cleaned = "\n".join(lines) + ("\n" if cleaned.endswith("\n") else "")
    return textwrap.dedent(cleaned)


def _repair_indentation_error(content: str, lineno: int, max_steps: int = 8) -> str | None:
    """
    Deterministically adjust indentation around `lineno` in memory to clear an IndentationError.
    Returns repaired content if `ast.parse` succeeds, otherwise None.
    """
    if lineno < 1:
        return None

    has_trailing_newline = content.endswith("\n")
    base_lines = content.splitlines()
    if lineno > len(base_lines):
        return None

    def _indent_len(line: str) -> int:
        return len(line) - len(line.lstrip(" "))

    def _set_indent(line: str, spaces: int) -> str:
        spaces = max(0, (spaces // 4) * 4)
        return (" " * spaces) + line.lstrip(" ")

    # Find nearest non-empty line above `lineno` as a reference indent
    prev_indent = 0
    for idx in range(lineno - 2, -1, -1):
        if base_lines[idx].strip():
            prev_indent = _indent_len(base_lines[idx])
            break

    candidate_indents = sorted(
        {
            0,
            4,
            8,
            12,
            16,
            prev_indent,
            max(0, prev_indent - 4),
            prev_indent + 4,
        }
    )

    for spaces in candidate_indents:
        trial_lines = list(base_lines)
        target_line = trial_lines[lineno - 1]
        if not target_line.strip():
            continue
        trial_lines[lineno - 1] = _set_indent(target_line, spaces)
        candidate_text = "\n".join(trial_lines) + ("\n" if has_trailing_newline else "")
        try:
            ast.parse(candidate_text)
            return candidate_text
        except SyntaxError:
            continue

    # If single-line adjustment wasn't enough, step back up to `max_steps` lines
    trial_lines = list(base_lines)
    for offset in range(1, min(max_steps, lineno) + 1):
        idx = lineno - offset
        if trial_lines[idx].strip():
            current = _indent_len(trial_lines[idx])
            for target_spaces in (0, 4, 8, prev_indent, max(0, current - 4)):
                trial_lines[idx] = _set_indent(trial_lines[idx], target_spaces)
                candidate_text = "\n".join(trial_lines) + ("\n" if has_trailing_newline else "")
                try:
                    ast.parse(candidate_text)
                    return candidate_text
                except SyntaxError:
                    continue

    return None


def _repair_syntax_error(content: str, lineno: int, end_lineno: int | None = None) -> str | None:
    """
    Deterministically fix common small-model SyntaxError patterns around `lineno`
    (such as unclosed '{' in f-strings, unterminated triple quotes, or unquoted docstring headers).
    """
    if lineno < 1:
        return None

    has_trailing_newline = content.endswith("\n")
    lines = content.splitlines()
    if not lines or lineno > len(lines):
        return None

    def _join(line_list: list[str]) -> str:
        return "\n".join(line_list) + ("\n" if has_trailing_newline else "")

    candidates: list[str] = []
    primary_idx = lineno - 1
    target_lines = sorted(
        {idx for idx in (primary_idx, (end_lineno or lineno) - 1) if 0 <= idx < len(lines)}
    )

    # 1. File-wide unmatched triple quotes
    for quote in ('"""', "'''"):
        if content.count(quote) % 2 == 1:
            candidates.append(_join(lines + [quote]))

    for idx in target_lines:
        line = lines[idx]
        stripped = line.strip()
        indent = line[: len(line) - len(line.lstrip(" \t"))]

        # 2. Stray docstring section header like "Args:" or "Returns:"
        if stripped.lower() in _DOCSTRING_HEADERS:
            trial = list(lines)
            trial[idx] = f"{indent}# {stripped}"
            candidates.append(_join(trial))

        # 3. Unclosed '{' or quote on the offending line
        open_braces = line.count("{") - line.count("}")
        if open_braces > 0:
            trial = list(lines)
            fixed_line = line.rstrip() + ("}" * open_braces)
            if fixed_line.count("'") % 2 == 1 and '"' not in fixed_line:
                fixed_line += "'"
            elif fixed_line.count('"') % 2 == 1 and "'" not in fixed_line:
                fixed_line += '"'
            trial[idx] = fixed_line
            candidates.append(_join(trial))

    for candidate_text in candidates:
        try:
            ast.parse(candidate_text)
            return candidate_text
        except SyntaxError:
            continue

    # 4. Fallback: insert closing delimiters after `primary_idx` or comment out `primary_idx`
    p_line = lines[primary_idx]
    p_stripped = p_line.strip()
    p_indent = p_line[: len(p_line) - len(p_line.lstrip(" \t"))]

    fallback_candidates: list[str] = []
    for extra in ('"""', "'''", '"', "'"):
        fallback_candidates.append(
            _join(lines[: primary_idx + 1] + [f"{p_indent}{extra}"] + lines[primary_idx + 1 :])
        )

    if p_stripped:
        fallback_candidates.append(
            _join(lines[:primary_idx] + [f"{p_indent}# {p_stripped}"] + lines[primary_idx + 1 :])
        )

    for candidate_text in fallback_candidates:
        try:
            ast.parse(candidate_text)
            return candidate_text
        except SyntaxError:
            continue

    return None

def _compile_or_repair_python(target: Path) -> bool:
    """Compile a .py file, attempting deterministic IndentationError/SyntaxError repair."""
    try:
        py_compile.compile(str(target), doraise=True)
        return True
    except py_compile.PyCompileError as exc:
        err = exc.exc_value
        if isinstance(err, SyntaxError) and err.lineno:
            original_text = target.read_text()
            if isinstance(err, IndentationError):
                repaired = _repair_indentation_error(original_text, err.lineno)
            else:
                repaired = _repair_syntax_error(original_text, err.lineno)

            if repaired is not None:
                target.write_text(repaired)
                py_compile.compile(str(target), doraise=True)
                print(
                    f"[fixer] Repaired {type(err).__name__} on line {err.lineno} "
                    f"in {target.name} deterministically."
                )
                return True
        raise


def _apply_unified_diff(original_text: str, diff_text: str) -> str | None:
    """Apply unified diff hunks cleanly; return None if hunks misalign."""
    orig_lines = original_text.splitlines(keepends=True)
    has_trailing_newline = original_text.endswith("\n") if original_text else True

    hunk_header_re = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
    lines = diff_text.splitlines()

    result: list[str] = []
    orig_idx = 0
    i = 0
    saw_hunk = False

    while i < len(lines):
        header_match = hunk_header_re.match(lines[i])
        if not header_match:
            i += 1
            continue

        saw_hunk = True
        old_start = int(header_match.group(1))
        target_idx = max(old_start - 1, 0)

        if target_idx < orig_idx or target_idx > len(orig_lines):
            return None

        result.extend(orig_lines[orig_idx:target_idx])
        orig_idx = target_idx

        i += 1
        while i < len(lines) and not hunk_header_re.match(lines[i]):
            hunk_line = lines[i]
            if hunk_line.startswith("\\"):
                i += 1
                continue
            if hunk_line.startswith("-"):
                orig_idx += 1
            elif hunk_line.startswith("+"):
                added = hunk_line[1:]
                result.append(added + "\n")
            elif hunk_line.startswith(" "):
                if orig_idx < len(orig_lines):
                    result.append(orig_lines[orig_idx])
                    orig_idx += 1
                else:
                    result.append(hunk_line[1:] + "\n")
            i += 1

    if not saw_hunk:
        return None

    result.extend(orig_lines[orig_idx:])
    out = "".join(result)
    if not has_trailing_newline and out.endswith("\n"):
        out = out[:-1]
    return out


def _is_ignored(rel_path: str, repo_root: Path) -> bool:
    proc = subprocess.run(
        ["git", "check-ignore", "-q", rel_path],
        cwd=repo_root,
        capture_output=True,
        text=True,
    )
    return proc.returncode == 0


def _sanitize_patch_path(raw_path: str, allowed_paths: set[str], repo_root: Path) -> Path | None:
    cleaned = raw_path.strip().split(":", 1)[0]
    if not cleaned:
        return None
    if allowed_paths and cleaned not in allowed_paths:
        return None
    resolved = (repo_root / cleaned).resolve()
    if repo_root.resolve() not in resolved.parents:
        return None
    return resolved


def run_fix_pass(
    repo_path: Path,
    repo_full_name: str,
    pr_number: int,
    model: str | None = None,
    max_threads_per_pass: int = 5,
) -> int:
    model = model or os.environ.get("FIXER_MODEL", "gpt-4o-mini")
    owner, repo_name = repo_full_name.split("/", 1)
    all_threads = fetch_unresolved_threads(owner, repo_name, pr_number)
    if not all_threads:
        return 0

    threads = all_threads[:max_threads_per_pass] if max_threads_per_pass > 0 else all_threads

    raw_paths = sorted({t["path"] for t in threads if t.get("path")})
    referenced_paths = [p for p in raw_paths if not _is_ignored(p, repo_path)]
    allowed_paths = set(referenced_paths)

    file_contents = []
    for rel_path in referenced_paths:
        full_path = repo_path / rel_path
        if full_path.exists():
            file_contents.append(f"=== {rel_path} ===\n{full_path.read_text()}")

    thread_descriptions = []
    for t in threads:
        msgs = "\n".join(
            f"  - @{c['author']['login'] if c.get('author') else 'bot'}: {c['body']}"
            for c in t["comments"]["nodes"]
        )
        thread_descriptions.append(
            f"Thread ID: {t['id']} | File: {t['path']}:{t['line']}\n{msgs}"
        )

    base_user_prompt = (
        "Unresolved review threads:\n"
        + "\n\n".join(thread_descriptions)
        + "\n\nCurrent files:\n"
        + "\n\n".join(file_contents)
    )

    last_compile_error: str | None = None
    written_files: list[tuple[str, Path]] = []
    fix_plan: FixResult | None = None

    for attempt in range(2):
        user_prompt = base_user_prompt
        if attempt == 1 and last_compile_error:
            user_prompt += (
                "\n\nYour previous patch failed Python compilation with:\n"
                f"{last_compile_error}\n"
                "Return valid, properly indented Python starting at column 0."
            )

        fix_plan = generate_structured(
            provider="ollama",
            model=model,
            system_prompt=FIXER_SYSTEM,
            user_prompt=user_prompt,
            schema=FixResult,
        )

        written_files = []
        for patch in fix_plan.file_patches:
            target = _sanitize_patch_path(patch.path, allowed_paths, repo_path)
            if not target:
                continue
            rel_clean = str(target.relative_to(repo_path.resolve()))
            if _is_ignored(rel_clean, repo_path):
                print(f"[fixer] Skipping ignored path: {rel_clean}")
                continue

            if patch.new_content is not None:
                updated_content = _normalize_new_content(patch.new_content)
            elif patch.diff is not None and target.exists():
                updated_content = _apply_unified_diff(target.read_text(), patch.diff)
                if updated_content is None:
                    print(f"[fixer] Failed to apply unified diff to {rel_clean}; skipping.")
                    continue
            else:
                print(f"[fixer] Cannot apply patch to {rel_clean}; missing content or target file.")
                continue

            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(updated_content)
            written_files.append((rel_clean, target))

        if not written_files:
            return 0

        try:
            for _, target in written_files:
                if target.suffix == ".py":
                    _compile_or_repair_python(target)
            last_compile_error = None
            break
        except py_compile.PyCompileError as exc:
            last_compile_error = str(exc)
            print(
                f"[fixer] Generated Python failed syntax check "
                f"(attempt {attempt + 1}/2), reverting patch: {exc}"
            )
            for rel_path, _ in written_files:
                run_git(["checkout", "--", rel_path], repo_path)
            written_files = []

    if not written_files or fix_plan is None:
        return 0

    # Stage only the files written in this pass
    for rel_path, _ in written_files:
        run_git(["add", rel_path], repo_path)

    run_git(["commit", "-m", fix_plan.commit_message], repo_path)
    run_git(["push"], repo_path)
    sha = run_git(["rev-parse", "--short", "HEAD"], repo_path)

    primary_thread_id = threads[0]["id"]
    reply_to_thread(primary_thread_id, f"{fix_plan.reply_summary} (fixed in `{sha}`)")

    for extra_thread in threads[1:]:
        reply_to_thread(
            extra_thread["id"],
            f"Addressed alongside `{primary_thread_id}` in commit `{sha}`.",
        )

    resolved_count = 0
    for thread in threads:
        thread_id = thread.get("id")
        if thread_id and resolve_review_thread(thread_id):
            resolved_count += 1
    print(f"[fixer] Resolved {resolved_count}/{len(threads)} thread(s).")
    return len(threads)


if __name__ == "__main__":
    import argparse
    from dotenv import load_dotenv

    load_dotenv()

    parser = argparse.ArgumentParser(description="Run local Ollama fix pass on unresolved PR threads")
    parser.add_argument("--pr", type=int, default=1, help="Pull request number")
    parser.add_argument("--repo", default=os.environ.get("TEST_REPO_FULL_NAME"), help="owner/repo")
    parser.add_argument("--path", default=os.environ.get("TEST_REPO_PATH"), help="Local repo path")
    parser.add_argument("--model", default=os.environ.get("FIXER_MODEL"), help="Ollama model")
    parser.add_argument(
        "--max-threads",
        type=int,
        default=5,
        help="Max unresolved threads to process per pass (0 for all)",
    )
    args = parser.parse_args()

    if not args.repo or not args.path:
        raise RuntimeError("Pass --repo/--path or set TEST_REPO_FULL_NAME/TEST_REPO_PATH in .env")

    count = run_fix_pass(
        repo_path=Path(args.path).expanduser().resolve(),
        repo_full_name=args.repo,
        pr_number=args.pr,
        model=args.model,
        max_threads_per_pass=args.max_threads,
    )
    print(f"Processed {count} unresolved thread(s)")