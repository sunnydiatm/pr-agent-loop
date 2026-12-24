# Architecture

How the code works, for someone about to change it. For usage and settings, see the [README](../README.md). For the
reasons behind it, see [decisions.md](decisions.md).

## Overview

There are two entry points, and the loop calls the reviewer:

```text
python -m pr_agent.reviewer          python -m pr_agent.pipeline
            |                                    |
            |                        check settings and local clone
            |                                    |
            +----------> run_review <------------+ <-----------------+
                             |                                       |
          diff -> batches -> LLM review -> LLM verify                |
                             |                                       |
                  comments, summary, status                          |
                             |                                       |
                 passed -----+----- findings to fix                  |
                   |                      |                          |
        assess older threads         run_fix_pass                    |
                   |                      |                          |
        YES -> resolve them    LLM fix -> validate -> show diff      |
                                          |                          |
                          YES -> run tests -> commit -> push --------+
```

## Modules

All are in `src/pr_agent/`.

| Module | Responsibility |
|---|---|
| `pipeline.py` | `run_pr_loop`: rounds, stopping conditions, what is sent to the fixer |
| `reviewer.py` | `run_review`: batching, both LLM stages, pass/fail, publishing. Holds `REVIEWER_SYSTEM` |
| `verifier.py` | `verify_findings`: second LLM call that judges each finding. Holds `VERIFIER_SYSTEM` |
| `fixer.py` | `run_fix_pass`: generate, limit, approve, test, commit, push, reply. Holds `FIXER_SYSTEM` |
| `historical_thread_resolver.py` | Assesses and resolves this account's older threads. Its prompt is inside `assess_historical_threads` |
| `repository_context.py` | Finds related Python, JavaScript and TypeScript files, and recognises test paths |
| `finding_tracker.py` | Tracks findings between rounds, in memory only |
| `llm_client.py` | `generate_structured`: the only place that calls an LLM. Rate-limit waits and error messages |
| `secret_filter.py` | Finds values that look like credentials, hides them and restores them |
| `gh_client.py` | GitHub access: PyGithub for REST, `requests` for GraphQL review threads |
| `git_ops.py` | Git commands and checks on the local clone |
| `schemas.py` | Pydantic models for LLM replies, and `SEVERITIES` |
| `config.py` | `Settings`, used by the loop |
| `cli.py` | Argument validation and `readable_errors` |
| `utils/diff_utils.py` | Numbers patch lines and finds added lines |

## Review: `run_review`

1. **Check state.** Closed, merged and, by default, draft PRs are skipped. A dry run skips this check.
2. **Read the diff.** `get_pr_diff_summary` fails if the PR changes while it is being read. Ignored files are set
   aside. Files without a patch are added to `incomplete`, unless empty. Pure renames of `is_source_file` paths are still
   reviewed, because importers may break.
   With `REVIEW_ONLY_CHANGES`, `_already_passed` finds files whose patch is identical to one in a commit that passed, and
   these are left out of the batches. The commit's status must come from this account and end with `_settings_marker`,
   a hash of the settings, rules and prompts. Any doubt or error means a full review.
3. **Split into batches** of about `REVIEW_BATCH_CHARS`, or one file each with `REVIEW_PER_FILE`. Batches beyond
   `REVIEW_MAX_BATCHES` are not reviewed, and are added to `incomplete`.
4. **Add background:** project rules from the base commit, and the PR title and description as unverified claims.
5. **For each batch:**
   - Build related-file context at the PR's head commit.
   - Ask for candidate findings, and discard those on files outside the diff.
   - Ask the verifier for one verdict per candidate: `VALID`, `INVALID` or `UNCERTAIN`. Only `VALID` ones are kept.
6. **Combine.** Repeats of a line are dropped unless more serious. If a source file has a blocking finding, findings in
   test files are only listed in the summary.
7. **Decide.** The PR passes if there are no blocking findings, no uncertain findings of a blocking severity, and
   `incomplete` is empty.
8. **Publish** as a `COMMENT` review plus a `pr-agent/review` commit status, after checking the head has not moved.
   Findings not on an added line, or within three lines of an open comment, go in the summary. Exact repeats are not
   posted again.

Files come from the local clone if it has the head commit, and otherwise from the GitHub API.

`ReviewResult.comments` holds only findings on added lines, so the loop never fixes ones listed only in the summary.

### Related-file context

`build_repository_context` handles Python, JavaScript and TypeScript. Python imports are parsed; the others are matched
with a pattern, relative imports only, and looked up in the list of files at the commit. It takes the changed files, then unchanged files that import them, then
their imports and likely test files. It is limited to 12 files, 60,000 characters (or the batch size, if smaller), 100
queued paths and 300 files scanned for callers. It can therefore miss callers, and the reviewer prompt says so.

## Loop: `run_pr_loop`

Before anything is posted, it checks settings, `FIXER_TEST_COMMAND`, and that the clone is clean and on the PR's latest
commit. Fork PRs skip the clone check because they are review-only.

Each round reviews the PR, then fixes up to `MAX_THREADS_PER_PASS` findings, most serious first. The loop stops when:

- The review passes. It then assesses older threads.
- The review did not pass but has no inline findings, so a human is needed.
- The PR comes from a fork.
- Every remaining finding was already attempted. A finding is sent to the fixer once per run.
- The fixer changed nothing, including when the user declines.
- GitHub does not show the pushed commit within about 30 seconds.
- An error is raised, for example because the fixer's tests failed.
- `--max-rounds` is reached. A fix pushed in the last round is not reviewed again.

`FindingTracker` identifies a finding by its path and normalised text, not its line. If the model rewords a finding, it
counts as new.

## Fix: `run_fix_pass`

1. Check for a clean clone, a branch other than `main` or `master`, a matching local and PR head, and no fork.
2. Read the target files. `_safe_target` rejects unsafe paths, symlinks and files without a finding.
3. Ask for complete new file contents, up to three times, feeding validation errors back. If a multi-file fix fails,
   try each file separately.
4. **Limit the scope:**
   - Python: edits must be inside the innermost function containing the finding, or the smallest statement outside
     functions. A guard clause just before it is allowed.
     So is a new import at the top of the file, if `_is_import_insertion` finds that it cannot affect other code.
   - Other files: edits must be within 20 lines of a finding, or the plan is rejected.
   - Out-of-scope Python edits are discarded if they do not change behaviour. Otherwise the plan is rejected, because
     the rest may depend on them.
5. Write the files, show the Git diff, and require `YES`. No input counts as no.
6. Run `FIXER_TEST_COMMAND` with a 300-second limit, and without environment variables that look like credentials.
7. Check that the files, staged paths, branch and PR head are still as expected, then commit.
8. Check the PR head again, push, and reply to matching threads.

Any failure before the commit restores the original bytes and unstages. After the commit, a failure leaves the commit
in place locally. A failed reply is only a warning.

## Older threads

After a passing review, `assess_historical_threads` finds unresolved threads started by this account whose first
comment looks like `**[SEVERITY]** ...`. The LLM marks each `FIXED`, `STILL_PRESENT` or `UNCERTAIN`. `FIXED` ones are
resolved only after `YES`, rechecking the PR head and thread before each.

The comment format is a contract: `run_review` writes it, and `_REVIEW_COMMENT_PATTERN` recognises it here and in the
fixer. Change them together, and keep recognising the old format.

## LLM replies and errors

- `generate_structured` asks for a JSON object and validates it against a Pydantic model.
- Secrets are hidden from every prompt here. The review also hides them in the diff before splitting it, so none is cut in
  half. Only the fixer's `file_patches` get the real values back; an unknown placeholder makes the reply unusable.
- `RuntimeError` and `ValueError` mean an unusable reply. Pydantic's `ValidationError` is a `ValueError`. The reviewer
  and verifier try twice and the fixer three times. The thread resolver treats failures as `UNCERTAIN`.
- `LLMServiceError` means the provider could not answer. The reviewer, verifier and fixer do not retry it.
- Rate limits are waited out if `retry-after` is at most 90 seconds, for up to 300 seconds per request.
- `ReviewResult` keeps usable findings when others are malformed, and counts the malformed ones.
- `readable_errors` turns expected errors into short messages. Other exception types keep their traceback.
- Missing files are recognised by `status == 404`, on both PyGithub errors and `FileMissingAtCommitError`.

## Where settings are read

`Settings` covers the loop. The reviewer reads the `REVIEW_*` settings straight from the environment, and
`llm_client.py` reads API keys and URLs, and `gh_client.py` reads the token and `GITHUB_API_URL`, so the reviewer works alone without the loop's settings.
