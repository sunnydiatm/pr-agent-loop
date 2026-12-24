# PR Agent Loop

Reviews GitHub pull requests with an LLM, posts the findings, and can fix them with your approval. It runs from
your machine, or as a GitHub Action for reviews only, and works with any model on OpenRouter, Groq or Ollama.

It is an automation starter, not a substitute for human review. Small local models miss bugs and mislabel their
severity, so treat a pass as a helpful signal, not proof. Try it on a disposable repository first.

## How it works

**Review**

1. Reads the PR's title, description and diff, plus related files for Python, JavaScript and TypeScript:
   imports, callers and tests.
2. Asks the LLM for findings, splitting large PRs into parts.
3. Asks the LLM again to verify each finding against the code. Findings judged invalid are dropped.
4. Posts inline comments marked `CRITICAL`, `MAJOR` or `NIT`, a summary of the verified result, and a
   `pr-agent/review` pass/fail status.

**Fix** (loop only)

1. Asks the fixer model to correct the findings, and checks that its edits stay close to them.
2. Shows you the exact diff. Nothing is run or committed unless you type `YES`.
3. Runs your test command. If it fails, the changes are rolled back.
4. Commits, pushes to the PR branch, and replies to the matching review threads.
5. Reviews the PR again, until it passes, nothing more can be fixed, or it reaches the maximum number of rounds.

When a review passes, the loop also checks its own older unresolved threads and offers to resolve those that the
current code shows are fixed.

## Setup

You need Python 3.11 or later and Git.

```bash
git clone <this-repository>
cd pr-agent-loop
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
cp .env.example .env
```

Then edit `.env`:

| Setting | Value |
|---|---|
| `GITHUB_TOKEN` | Token with read/write access to contents, pull requests and commit statuses |
| `REVIEWER_PROVIDER`, `REVIEWER_MODEL` | `openrouter`, `groq` or `ollama`, and that provider's name for the model |
| `FIXER_PROVIDER`, `FIXER_MODEL` | The same, for fixes |
| `OPENROUTER_API_KEY` | Needed if either provider is `openrouter` |
| `GROQ_API_KEY` | Needed if either provider is `groq` |
| `FIXER_TEST_COMMAND` | Test command of the repository being reviewed, as a JSON array. Needed for the loop |

Ollama models must be installed first, for example with `ollama pull qwen2.5-coder:7b`.

Groq's free plan limits tokens per minute, so a large PR may be too big for it. Lowering `REVIEW_BATCH_CHARS` makes each
request smaller.

## Usage

Run these from this repository with the virtual environment active.

### Review only

```bash
python -m pr_agent.reviewer --repo owner/repository --pr 123 --path /path/to/clone
```

This posts the review to the PR and never changes code. `--path` is optional: if that clone contains the PR's latest
commit, files are read from it instead of through what can be hundreds of GitHub API calls.

Add `--dry-run` to print the review without posting comments or a status. It also works on draft, closed and merged
PRs. The code is still sent to the LLM.

### Review every PR automatically

Copy [`examples/review-workflow.yml`](examples/review-workflow.yml) into `.github/workflows/` of the repository to be
reviewed, and add your provider's API key as an Actions secret. GitHub then reviews each PR when it is opened or updated.

It only reviews. PRs from forks and Dependabot are skipped, because GitHub does not give them secrets. Each push starts
a full review, which counts towards your provider's limits. The job stays green when a review finds problems: look at the
`pr-agent/review` status instead.

### Review and fix

Check out the PR branch in a local clone, with its latest commit and no uncommitted changes to tracked files. The loop
checks this before it reviews or posts anything, and tells you what to run if something is wrong. Then:

```bash
python -m pr_agent.pipeline --repo owner/repository --pr 123 --path /path/to/clone --max-rounds 1
```

| Option | Default |
|---|---|
| `--repo`, `--pr`, `--path` | `TEST_REPO_FULL_NAME`, `TEST_PR_NUMBER`, `TEST_REPO_PATH` |
| `--max-rounds` | `MAX_ROUNDS`, or 3 |
| `--reviewer-model`, `--fixer-model` | `REVIEWER_MODEL`, `FIXER_MODEL` |

All tests must pass for a fix to be committed, so tests that already fail will block it unless the fix repairs them.

## What passes

A PR passes if all of it was reviewed and no `CRITICAL` or `MAJOR` findings remain. `NIT`s are still posted, but do not
stop it passing or get fixed on their own. Set `REVIEW_FAIL_ON` to change this. These also stop a PR passing, and are
explained in the summary:

- Files GitHub returns without a diff, such as images and very large files. Empty files and pure renames of Python,
  JavaScript and TypeScript files are fine.
- Changed files that could not be read as text.
- Findings that were malformed, could not be verified (unless they are only `NIT`s), or pointed outside the diff.
- Parts of a PR beyond the size limit.

While a source file has a finding that stops the PR passing, findings in test files are only listed in the summary,
because a test may be failing just because of that bug. They are not commented on or fixed until the source is.

Verified findings that are not on an added line, such as a removed check, go in the summary. A line that
already has an open comment from the same account is not commented on again, and a finding within three lines of one
goes in the summary instead.

The status is not a formal GitHub approval.

## What it supports

| Pull request | Review | Fix |
|---|---|---|
| Python | With related files | Within the function that has the finding |
| JavaScript and TypeScript | With related files, found through relative imports | Within 20 lines of the finding |
| Other languages and text files | Diff, and the full file when verifying | Within 20 lines of the finding |
| From a fork | Yes | No |
| Draft | Only with `REVIEW_DRAFTS=true` | Same |
| Closed or merged | Dry run only | No |
| Images and other binary files | Listed for human review | No |
| Lockfiles and generated files | Ignored and listed | No |

A PR that contains only ignored files does not pass.

## Configuration

These are optional. `.env.example` lists every setting.

| Setting | Default | Purpose |
|---|---|---|
| `MAX_ROUNDS` | 3 | Review and fix rounds |
| `MAX_THREADS_PER_PASS` | 5 | Findings fixed per round, most serious first. The rest wait for the next round |
| `REVIEW_FAIL_ON` | `MAJOR` | Lowest severity that stops a PR passing: `CRITICAL`, `MAJOR` or `NIT` |
| `REVIEW_DRAFTS` | `false` | Review draft PRs |
| `REVIEW_IGNORE` | Lockfiles and generated files | Comma-separated patterns, such as `*.lock,vendor/*`. Replaces the default list; an empty value reviews everything |
| `REVIEW_BATCH_CHARS` | 100000 | Size of each part of a large PR. Lower it for models with a small context window |
| `REVIEW_MAX_BATCHES` | 20 | Most parts reviewed |
| `GITHUB_API_URL` | `https://api.github.com` | For GitHub Enterprise Server, `https://<your host>/api/v3` |
| `REVIEW_PER_FILE` | `false` | Review one file per request, still with its related code. Uses more requests. Files are reviewed together if there would be more than `REVIEW_MAX_BATCHES` parts |
| `REVIEW_ONLY_CHANGES` | `false` | Skip files whose changes already passed an earlier review of the same PR. See below |

### Reviewing only what changed

By default every review covers the whole PR. With `REVIEW_ONLY_CHANGES=true`, a file is skipped if its diff is exactly the
same as in a commit of this PR that already passed, reviewed by the same account. This saves requests on PRs that get
many pushes.

Everything is reviewed again if no earlier commit passed, if a file is no longer part of the PR, or if the model, project
rules, `REVIEW_FAIL_ON`, `REVIEW_IGNORE` or this tool's prompts changed. The summary names the files that were skipped.

It is less thorough: a new change that breaks a skipped file is found only if the reviewer notices it from the changed
file and its related code.

### Troubleshooting

Expected problems, such as a rejected token, a missing model or a rate limit, end with a short message. Set
`PR_AGENT_DEBUG=1` to see the full traceback instead.

If the LLM provider asks for a short wait, as with a per-minute limit, the tool waits and tries again for up to five
minutes per request. It stops straight away for longer waits, such as a used-up daily limit.

### Project rules

To have your team's conventions enforced, add a `.pr-agent.md` file to the root of the repository being reviewed:

```markdown
- Public functions need type annotations.
- Never log email addresses.
```

It is read from the PR's base branch, so a PR cannot change the rules it is reviewed against.

## Safety

- **Your code is sent to the LLM provider you configure.** Values in well-known formats, such as GitHub tokens, AWS keys
  and private keys, are hidden first, and the review names the changed files that contain them. Passwords and other
  secrets without a recognisable format are not found.
- **The PR's code runs on your machine** when you approve a fix and its tests run. Environment variables that look
  like credentials are removed from the test process, but files such as `.env` remain readable. Use a sandbox for PRs
  you do not trust.
- The fixer refuses to run on `main` or `master`, or if the PR has changed since it was reviewed.
- If a push fails, the fix stays as a local commit.

## Limitations

- Fixes are always started by hand. Only reviews can run automatically.
- The fixer cannot change anything outside the function it is fixing, except to add an import. The import must come from
  the standard library or a package the file already uses.
- Do not run two loops on the same clone at once.

## Development

```bash
python -m pytest
```

The tests replace GitHub and the LLM with fakes, so they need no keys or network.

They run on every pull request, and must pass before it can be merged into `main`.

| Module in `src/pr_agent` | Role |
|---|---|
| `pipeline.py` | The review and fix loop |
| `reviewer.py`, `verifier.py` | Finding and verifying issues |
| `fixer.py` | Generating, checking, committing and pushing fixes |
| `historical_thread_resolver.py` | Resolving older review threads |
| `repository_context.py` | Finding related files |
| `secret_filter.py` | Hiding secrets from the LLM |
| `finding_tracker.py` | Tracking findings between rounds |
| `cli.py` | Checking arguments and explaining errors |
| `config.py`, `schemas.py` | Settings, and the format of LLM responses |
| `gh_client.py`, `git_ops.py`, `llm_client.py` | GitHub, Git and LLM access |

For more detail, see [architecture](docs/architecture.md), [decisions](docs/decisions.md),
[development](docs/development.md) and the [plan](docs/plan.md). `CLAUDE.md` guides AI coding agents.
