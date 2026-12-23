# Plan

Where the project stands and what could come next. Update it when work starts, finishes or is ruled out.

Last updated: 2026-12-23

## Goal

Give useful, verified PR reviews and small, safe fixes, with a human approving every code change. It supports human
review and does not replace it.

## Done

- Two-stage review with inline comments, summary and commit status
- Fix loop with approval, tests, rollback and push
- Resolving older threads that are fixed
- OpenRouter, Groq and Ollama
- Large PRs, non-Python files, renames, deletions and fork PRs (review only)
- Severity cut-off, ignore list and project rules
- Dry run, readable errors and waiting out short rate limits
- Tests on every PR

## In progress

Nothing recorded.

## To confirm

These were left open in PR descriptions. Check whether they have been done since:

- Generating fixes through Groq on a real PR (#8)
- The live test of `REVIEW_PER_FILE` (#11). #12 mentions a real one-file-at-a-time review that finished, but not what it
  found.

## Possible next work

**Not agreed or prioritised.** These come from the README's limitations and gaps seen in the code. Ask the user before
starting one.

- Run reviews automatically, from a GitHub Action or webhook. Fixes need someone to type `YES`, so this suits reviews
  only.
- Review only what changed since the last review. Today every review covers the whole PR.
- Let the fixer add imports. This would loosen a deliberate limit, so read [decisions.md](decisions.md) first.
- Find related files for languages other than Python.
- Scan diffs for secrets before sending them to an LLM provider.
- Support GitHub Enterprise Server.
- Run Ruff in CI. It is already a development dependency.
- Measure review quality on a fixed set of PRs, so prompt and model changes can be compared.

## Ruled out

Nothing recorded. Human approval of every fix is central to the current design, so do not remove it without asking.
