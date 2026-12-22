# PR Agent Loop

A guarded, local-first GitHub PR review/fix loop using an OpenAI-compatible LLM endpoint.
It supports OpenRouter and Ollama.

## Important safety behavior

- Run the loop against a local clone already checked out to the pull request branch.
- PRs from forks are review-only.
- A PR is only approved when all of it was reviewed. Files GitHub returns without a diff, unreadable files and unusable findings are listed in the summary and block approval.
- The result is shown on the PR as a `pr-agent/review` status. It never counts as a formal GitHub approval.
- Closed, merged and draft PRs are skipped.
- Lockfiles and generated files are not reviewed. They are listed in the summary, and a PR containing nothing else is not approved.
- Verified findings that do not fall on an added line go in the review summary instead of an inline comment. Lines that already have an open comment from this account are not commented on again.
- The fixer refuses uncommitted changes to tracked files, detached HEADs, and `main`/`master` by default.
- It can only change files with findings. In Python files, edits must stay within the statement containing the finding. In other files, they must stay within 20 lines of it.
- You approve the exact diff before the test command runs. Environment variables that look like credentials are removed from the test process, but the PR's code still runs on your machine, so use a sandbox for PRs you do not trust.
- It commits and pushes only after the tests pass, then replies to the matching review threads.
- Old threads are resolved only when the current code shows they are fixed and you approve it.

This is an automation starter, not a substitute for human code review. Test it on a disposable repository/branch first.

## Setup

```bash
git clone <your-repository>
cd <your-repository>
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
cp .env.example .env
```

Edit `.env` and set:
- `GITHUB_TOKEN`: token with repository contents, pull-request and commit-status read/write permissions.
- `TEST_REPO_PATH`: absolute path to a local clone checked out to the PR branch.
- `TEST_REPO_FULL_NAME`: `owner/repository`.
- `TEST_PR_NUMBER`: PR number.
- `FIXER_TEST_COMMAND`: your project's test command as a JSON array. The loop will not start without it.
- OpenRouter key/model and/or a running Ollama server/model.

For Ollama, for example:

```bash
ollama serve
ollama pull qwen2.5-coder:7b
```

## Run one review

```bash
python -m pr_agent.reviewer --repo owner/repository --pr 123 --path /absolute/path/to/clone
```

`--path` is optional. If the clone contains the PR's latest commit, files are read from it instead of through
hundreds of GitHub API calls. The review is posted to the PR.

## Run one review and fix pass

```bash
python -m pr_agent.pipeline --repo owner/repository --path /absolute/path/to/clone --pr 123 --max-rounds 1
```

## Run the loop

```bash
python -m pr_agent.pipeline --repo owner/repository --path /absolute/path/to/clone --pr 123 --max-rounds 3
```

## Configuration

See `.env.example`. `REVIEWER_PROVIDER` and `FIXER_PROVIDER` can each be `openrouter` or `ollama`.
`REVIEW_DRAFTS=true` also reviews draft PRs. `REVIEW_IGNORE` is a comma-separated list of file patterns that
replaces the built-in ignore list, for example `*.lock,vendor/*`. Set it to an empty value to review everything.

To give the reviewer your team's conventions, add a `.pr-agent.md` file to the root of the repository being
reviewed. It is read from the PR's base branch, so changes to it apply once they are merged.

Large PRs are reviewed in parts of `REVIEW_BATCH_CHARS` characters, up to `REVIEW_MAX_BATCHES` parts. Lower the
first for local models with a small context window. Anything beyond the limit is reported as not reviewed.

## Known limitations

- Binary files and files too large for GitHub to return as a diff need a human review.
- Related files are only found for Python. Other languages are reviewed from the diff.
- The fixer asks for complete files, not patch hunks, and cannot add imports or helpers outside the statement it is fixing.
- The pipeline is sequential. Do not run multiple fixer instances against the same working tree.
- Add project-specific tests and policy checks before enabling unattended operation.
