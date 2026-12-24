# Development

Setup and commands are in [CLAUDE.md](../CLAUDE.md) and the [README](../README.md).

## Tests

- GitHub and the LLM are always faked. Never add a test that needs a key or the network.
- Import from `src.pr_agent`, as the existing tests do. `pr_agent` would be loaded as a separate copy, so patches made
  to one would not affect the other.
- Patch a name where it is used. `reviewer.py` imports `get_pr_head` directly, so patch `reviewer.get_pr_head`, not
  `gh_client.get_pr_head`.
- There is no `conftest.py`. Fixtures live in the test file that uses them.
- `test_git_integration.py` runs real Git against temporary repositories with a local bare remote. Use it for changes to
  committing, pushing or rolling back.
- `test_pr_types.py` holds regression tests for unusual PRs: renames, deletions, binaries, forks, CRLF and similar. Its
  `review` fixture runs a whole review with fakes.
- Other test files match the module they cover. `test_llm_errors.py` covers provider failures.

CI runs `python -m ruff check .` and `python -m pytest -q` on Python 3.11 and 3.13. The rule protecting `main` requires those jobs by name, so
renaming them in `.github/workflows/tests.yml` also means updating the rule.

The Ruff rules are listed in `pyproject.toml`, so a new Ruff version cannot add rules by itself. `python -m ruff check .
--fix` applies the safe fixes.

## Trying a change on a real PR

Fakes cannot show whether a prompt works. After changing a prompt, use `--dry-run` on a disposable PR, with the user's
agreement because it sends code to the LLM provider. Run it several times, since replies vary, and record the model and
results in the PR description.

## Measuring review quality

`evals/cases` holds small, made-up PRs with known bugs, and two without any. `evals/run.py` reviews them with the real
LLM and counts what was found. Nothing is read from or posted to GitHub, but it uses your provider's quota: usually two
requests per case and run, and more with `REVIEW_PER_FILE`.

```bash
python -m evals.run --runs 3 --json results.json
python -m evals.run missing_await broken_caller --model another/model
```

Replies vary, so compare several runs before and after a change, with the same model and settings. A finding counts if it
is within five lines of the bug, which does not prove that it describes the bug: read the saved reviews before relying on
a small difference. The cases are few and simple, so they show that a change made things worse more reliably than how
good reviews are in general.

To add a case, put the changed files in `after/`, and their old versions and any unchanged files in `before/`. In
`case.json`, `near` is text that appears on one line of the changed file, at the bug. Nothing in the files may hint at it.

## Common changes

**Add a setting**
1. Read it in `config.py` if the loop uses it, or in `reviewer.py` if a standalone review does.
2. Reject invalid values with a `ValueError` that names the setting.
3. Add it to `.env.example` and the README, and test the default and an invalid value.

**Add an LLM provider**
1. Add it to `Provider`, the `valid` set, `Settings` and `validate_for_runtime` in `config.py`.
2. Add it to `PROVIDER_NAMES` and `_client_for` in `llm_client.py`. The client assumes an OpenAI-compatible API.
3. Check that `_explain_api_error` gives useful advice for it.
4. Update `.env.example`, the README and the tests.

**Change a prompt or reply format**
1. Keep the JSON described in the prompt in step with `schemas.py`.
2. Keep the instructions that treat code and PR text as untrusted data.
3. Update the fakes in the tests, then try it on a real PR as above.

**Add a reason a PR cannot pass**
1. Append a plain-language reason to `incomplete` in `run_review`. This blocks the pass and explains it in the summary.
2. Add it to "What passes" in the README.
