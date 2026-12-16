# ple-harness-v2

Harness v1 for the Kaggle PLE competition (Google — Agent Harness on
Physical-Engineering's Last Exam). Fork of the kit's `sample_submissions/
plan-verify` (Apache-2.0, Google), plus the three blocks the plan calls for.

## Layout

| File | What it is |
|---|---|
| `serve.py` | plan-verify's planner → worker → verifier loop, plus MCP tools, the civil/structural checklist in the worker/verifier prompts, and the token/cost budget |
| `taskbridge.py` | Kit protocol implementation (verbatim copy) |
| `mcp_client.py` | Lazy per-server MCP clients over `taskbridge.MCPClient` (Streamable HTTP); bounded tool-catalog summaries, clipped call results |
| `prompts/checklist.md` | Civil/structural self-check checklist (same text as `CHECKLIST` in `serve.py`) |
| `submission.yaml` | Entry: `ple-harness-v2`, `model_api: google-cloud/gemini-3.8-flash` (cheap end; the cross-model comparison target — the strong end is Opus 5.5, see harness-plan.md §4) |
| `requirements.txt` | Pinned `openai==3.26.1`, `websockets==15.0.1` (as plan-verify) |
| `local_eval.py` | Local smoke evaluator: fake evaluator speaking the serve protocol, no Docker needed; runs one task against a copy of its filesystem and tries the task's own `tests/verify.py` |
| `run_checker.py` (v2) | Runs a task's own checker (`tests/verify.py`, or `frontier_eval/evaluate.py` for data-center-site-model) against a workdir, applies `paper_score.py`, prints reward + failing-items list; injected into the agent workdir by `local_eval.py` |
| `rebuild-grader.sh` (v2) | Rebuilds the local grading replica after a VM replacement (grader user, `/grader`, ple-grader-venv, `/usr/local/bin/python` wrapper, `.dc-grader-venv` check) + self-test; sudo-able, idempotent, no passwords |
| `runs/_v2-resume.md` (v2) | Resume state for the v2 re-runs (blocker, commands, model-switch alternative) |
| `tests/test_mcp_client.py` | MCP client unit test against a mock Streamable HTTP server (JSON + SSE) |
| `runs/` | Smoke-run outputs (`runs/<task>/`: workdir, transcript.jsonl, logs.txt, final_message.txt, summary.json, grade.json when grading ran) |

## What was added over plan-verify

1. **MCP tools** (`mcp_client.py` + two worker tools in `serve.py`):
   `mcp_list_tools(server)` and `mcp_call(server, tool, arguments)`.
   Clients initialize lazily per server and are cached per task; the tool
   catalog is summarized (names + one line each, 8,000 chars max) because a
   catalog can hold hundreds of tools (~500 KB). Failures come back as error
   strings so the run continues without that server. Planner/verifier stay
   read-only (bash + read_file only).
2. **Civil/structural checklist** in the worker prompt (compute with code,
   units next to every number, load cases + sources, code clauses only from
   task files, deliverable inventory check, drawing/model consistency, no
   invented numbers) and a shorter recompute-focused version in the verifier
   prompt.
3. **Token/cost budget**: every model reply's usage is accumulated
   (`BUDGET`); `HARNESS_MAX_INPUT_TOKENS` (default 6,000,000) /
   `HARNESS_MAX_TOTAL_TOKENS` (default 8,000,000) per task force a wrap-up
   when reached, and the final message carries a token-usage footnote.
   (Paper baseline: strongest config averages ~27M tokens / $17.18 per task.)

## What changed in v2 (2026-12-04)

1. **Checker gate** (`run_checker.py`): the worker/verifier run the task's
   own checker in-session (`python3 run_checker.py`, injected into the
   workdir by `local_eval.py`). It refreshes `/grader` from the dataset
   copy of `tests/grading`, runs `tests/verify.py` (or the DC
   `evaluate.py`), applies `paper_score.py` (the official `test.sh` step —
   the leaderboard reward is the paper re-score, not the grader's
   `combined_score`), and prints reward + failing items. The verifier
   passes only on a checker grade with an empty failing list; any failing
   item is a numbered gap. In the real Docker eval the checker is
   unavailable by design — graders live only in the verifier container
   and the harness never sees them (kit `eval/README.md`); the equivalent
   there is the official post-hoc grading, and the prompts say so
   (report CHECKER UNAVAILABLE, never claim a pass).
2. **Forced recompute**: worker/verifier prompts require every key number
   to come from a script whose path + output are pasted; the worker must
   run the checker and fix its failing items before the final summary.
3. **Context discipline**: no whole-file/CSV dumps (head/grep/python
   summaries); planner ~20 calls, worker first exploration ~30 calls.
4. **Grading replica rebuild** (`rebuild-grader.sh`): the replica lives in
   `/etc` + `/usr/local`, which a VM replacement wipes — the script
   rebuilds it (grader user, `/grader`, venv with the tests/Dockerfile
   pins, `/usr/local/bin/python` wrapper) and self-tests on the saved v1
   submissions (frame grader 0.0466 / paper 0.1665; DC 0.0
   GEOMETRY_INVALID). Two fixes found while building it: the fresh venv
   top dir is 0700 (the `grader` user needs `chmod -R a+rX`), and
   `paper_score.py` run as `grader` cannot traverse the root-only workspace,
   so it is staged into a world-readable temp dir.
5. **Checks-judge tasks locally measurable**: the local judge defaults to
   the free Gemini endpoint (`gemini-3.5-flash-lite`, labelled
   APPROXIMATE; official judge is Claude Opus 5.5). Verified on the v1
   foundation-strategy submission: grader 0.0159 / paper 0.078125.
6. **v1 score correction**: frame-extension-method's v1 "0.0466" is the
   grader's reward; the official-equivalent (paper) score is **0.1665**.
   v2 comparisons use paper scores throughout.

Re-run status: **blocked 2026-12-04 ~12:00 CST** — the free-tier
`gemini-3.5-flash-lite` daily quota (500 requests/day) is exhausted; the
frame v2 attempt died 11 min in (planning). Resume after ~16:30 CST;
commands in `runs/_v2-resume.md`. See `SMOKE-REPORT.md` for the v2 table
(pending).

## Model used locally

Free Gemini through the key already on this machine
(`~/.config/pageindex/api_key`, also used by `doudian/bakeoff/`):

- `OPENAI_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai`
- `MODEL_NAME=gemini-3.5-flash-lite` (verified working 2026-12-04; note
  `gemini-2.5-flash-lite` and `gemini-2.0-flash` return 404 for this key —
  those names are retired, the current free names are the `gemini-3.5-*` /
  `gemini-3.1-*` / `gemini-3.6-*` family)
- `REASONING_EFFORT=high` (accepted by the endpoint; `max` is refused for
  Gemini)

No key is stored in this repo; `local_eval.py` reads the key file at runtime
and never prints it.

## Smoke run (local, no Docker)

```bash
cd harness
.venv/bin/python local_eval.py --task frame-extension-method --timeout 3600
```

`local_eval.py` copies the task filesystem to `runs/<task>/workdir`, starts
`serve.py`, speaks the serve protocol to it, and on `done` checks the task
card's deliverables and tries `tests/verify.py`. Smoke set (★★, no MCP
servers): `frame-extension-method`, `foundation-strategy`,
`eor-review-corrections`. Checks-judge tasks need the LLM judge, which the
local verifier cannot reach, so their local grade is "not measured" — the
smoke signal for them is end-to-end completion + deliverables present.

### Local grading replica (2026-12-04, verified working)

Rebuild after a VM replacement with `sudo bash harness/rebuild-grader.sh`
(it recreates everything below and self-tests; see "What changed in v2").

`tests/verify.py` expects the verifier container: user `grader`,
`/grader` holding the task's `grading/` tree, and the verifier-image pip
set. Replicated on this VM (all outside the dataset — the dataset is never
modified):

- `useradd --system --no-create-home --shell /usr/sbin/nologin grader`
- `/usr/local/lib/ple-grader-venv` with the `tests/Dockerfile` pip pins
  (openpyxl, python-docx, PyMuPDF, reportlab, numpy, scipy, ezdxf,
  CoolProp, pdfplumber, xlrd, Pillow); `/usr/local/bin/python` is a wrapper
  script `exec /usr/local/lib/ple-grader-venv/bin/python "$@"` (a plain
  symlink does not work — the venv is only activated when invoked by its
  own path, otherwise `fitz` etc. are invisible).
- `try_grade()` refreshes `/grader` from the dataset copy of the task's
  `tests/grading/` before each run (copy, not symlink, so grader writes
  never touch the dataset), then runs `verify.py` as root (it `chown`s and
  `runuser`s to `grader` itself).

Result for `frame-extension-method`: **combined_score 0.0466, valid 1.0,
31 items, mean_p 0.4305** — see `runs/frame-extension-method/summary.json`.
The harness-internal verifier said PASS while the official grader scored
0.0466: most hard check families were 0 (strength gain, shoring/reshoring,
scaffold, crane/yard/workspace caps, gang cap, egress, register recall).
The deliverables look complete but the numbers do not satisfy the grader
— verifier PASS is a weak signal, and the next harness iteration must make
the worker/verifier actually recompute against the rulebook values instead
of trusting plausible-looking output.

## Smoke results (2026-12-04, gemini-3.5-flash-lite free tier)

4/4 tasks completed end-to-end with deliverables; details in
`SMOKE-REPORT.md` and `runs/<task>/summary.json`.

| Task | Wall | Calls | Input tok | Official grade |
|---|---|---|---|---|
| frame-extension-method (checks) | 8.2 min | 72 | 1,713,515 | **0.0466** (valid 1.0) |
| foundation-strategy (checks-judge) | 14.7 min | 112 | 3,345,177 | not measurable locally (LLM judge) |
| eor-review-corrections (checks-judge) | 23.5 min | 115 | 4,434,732 | not measurable locally (LLM judge) |
| data-center-site-model (checks, IFC) | 31.1 min | 95 | 2,929,343 | **0.0** (GEOMETRY_INVALID) |

**Headline: the internal verifier is too weak.** Frame got verifier PASS
but 0.0466 from the official grader; data-center's worker claimed the model
was "validated" but the task evaluator says GEOMETRY_INVALID (DH_P2 overlaps
SUB, roads cross buildings). Next iteration: run the task's own checker
before declaring done, and make the verifier recompute numbers against the
rulebook. Also fixed in `local_eval.py`: agent cwd now follows the task
Dockerfile WORKDIR (data-center wrote its model one level too high under the
old code); token burn is 1.7–4.4M input tokens/task with no caching — a
cost-axis risk at paid prices.

## Known gaps (not fixed in v1)

- **Docker is not installable on this VM** (`apt` has no docker.io
  candidate), and `eval/run.py` needs Docker + Harbor + the ~17 GB MCP world
  images. Full 29-task runs and `kit check` belong on the rented eval VM
  (see harness-plan.md §7–8); this repo's smoke path is `local_eval.py`.
- The MCP client is unit-tested against a mock server only; it has not yet
  talked to a real task MCP server (needs the Docker world). First real
  contact should be a rubric task with MCP (`engineers-estimate-check`).
- Rubric/checks-judge grading needs the official judge (Claude Opus 5.5);
  local grades are only a relative signal.

> Note: filenames cited here that are not in this package (host-side records, host runtime, or task-data layout paths) are not shipped files.
