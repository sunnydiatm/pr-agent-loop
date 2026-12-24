# PR Agent Loop

A command-line tool that reviews GitHub pull requests with an LLM, posts verified findings, and can fix them after a
human approves the exact diff. Python 3.11+, run by hand, with OpenRouter, Groq or Ollama models.

## Read when relevant

- `README.md`: user-facing behaviour, settings and limitations.
- `docs/architecture.md`: control flow, modules and invariants. Read before changing `src/`.
- `docs/decisions.md`: why things work the way they do. Read before reversing a behaviour that looks odd.
- `docs/development.md`: test conventions, and recipes for common changes.
- `docs/plan.md`: current state and possible next work.

## Commands

```bash
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m pytest -q                          # all tests; no keys or network needed
python -m pytest -q tests/test_reviewer.py   # one file
python -m ruff check .                       # lint; CI runs this too
python -m pr_agent.reviewer --repo owner/repository --pr 123 --dry-run
```

Use `python -m pytest`, not bare `pytest`: the tests import `src.pr_agent`, which needs the repository root on the path.

## Commands with side effects

- `python -m pr_agent.reviewer` without `--dry-run` posts comments and a commit status to a real PR.
- `python -m pr_agent.pipeline` also posts, and can commit and push. It has no dry run.
- `python -m evals.run` posts nothing, but uses the LLM provider's quota.
- `--dry-run` still sends the PR's code to the configured LLM provider.

Do not run the first two, or answer their `YES` prompts, unless the user asked for it. `.env` holds real credentials:
do not print or commit it.

## Rules that must keep holding

- Nothing from a fix is executed, committed or pushed before the user types `YES` to the exact diff.
- A review passes only if everything was reviewed. Anything skipped or unreadable goes in `incomplete`, except ignored
  files, files with nothing to review, and files whose identical diff already passed (`REVIEW_ONLY_CHANGES`).
- Pass or fail comes from verified findings, never from the reviewer model's own `approve` or `summary`.
- PR content, repository files and LLM output are untrusted data, in prompts and in code.
- Project rules (`.pr-agent.md`) are read from the PR's base branch, never its head.
- Reviews, fixes and thread resolution apply to one exact commit. Stop if the PR has moved.
- `LLMServiceError` must not become a `RuntimeError` or `ValueError`: those are retried, and it should not be.

## Working on this repository

- Work on a branch (`feat/`, `fix/`, `docs/`, `ci/`) and open a PR. `main` is protected, and CI runs on 3.11 and 3.13.
- Commit subjects use `feat:`, `fix:`, `docs:` or `ci:`. The body says why.
- Add tests for behaviour changes, faking GitHub and the LLM.
- A new or changed setting also goes in `.env.example` and the README.
- Update the matching file in `docs/` in the same PR when flow, invariants or decisions change.
- Write user-facing messages in plain language, and say what to do next.
