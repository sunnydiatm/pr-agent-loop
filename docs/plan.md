# Plan

Where the project stands and what could come next. Update it when work starts, finishes or is ruled out.

Last updated: 2026-12-24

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
- Letting fixes add safe imports
- Related files for JavaScript and TypeScript
- Skipping files that already passed, with `REVIEW_ONLY_CHANGES`
- A benchmark of review quality, in `evals/`
- Hiding secrets from the LLM
- GitHub Enterprise Server, through `GITHUB_API_URL`. Not yet tried against a real server
- An example GitHub Actions workflow for reviews. Not yet run on a real PR
- Tests and Ruff on every PR

## In progress

Nothing recorded.

## To confirm

These were left open in PR descriptions. Check whether they have been done since:

- Generating fixes through Groq on a real PR (#8)
- The live test of `REVIEW_PER_FILE` (#11). #12 mentions a real one-file-at-a-time review that finished, but not what it
  found.
- The example review workflow and `REVIEW_ONLY_CHANGES` on a real PR, and `GITHUB_API_URL` on a real Enterprise server.
- A fix that adds an import, with a real model.

## Possible next work

**Not agreed or prioritised.** These come from the README's limitations and gaps seen in the code. Ask the user before
starting one.

- Find related files for more languages, and for JavaScript path aliases such as `@/utils`.
- Stop the reviewer reporting that a newly added file already exists. The benchmark showed this once: the file is in the
  diff and again in the repository context, and the verifier accepted the finding.
- Add harder benchmark cases. All six bugs were found in the first run, so these leave little room to show improvement.

## Ruled out

Nothing recorded. Human approval of every fix is central to the current design, so do not remove it without asking.
