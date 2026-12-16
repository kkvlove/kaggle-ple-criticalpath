# ple-harness-v2: A Verification-First Harness for Physical-Engineering's Last Exam

Repository: https://github.com/kkvlove/kaggle-ple-criticalpath
Frozen commit: 7e081c153cfa3116c52ddf6afb9e675b3e462ce6

Selected candidate: BV (conservative). CA was evaluated and rejected: its
$3.33 saving does not justify sub-6 in bar spacing (Section 6). Numbers
below come from the 2026-12-16 checker re-run and gate audit; local scores
are labelled approximate where the official judge was unavailable.

## 1. Overview

Stage 1 format: Writeup at most 2,000 words,
5 criteria totalling 100 points, 3 required figures; plus a public GitHub
repository (submission.yaml, serve.py/harness.py, Apache-2.0/MIT, unpacked
artifacts/ at most 512 MiB/10,000 files) and 40-character commit SHA. Rubric: insight/failure 25, engineering
reasoning 25, cross-model 15, efficiency/scaling 20, clarity/visuals 15.
Required figures: architecture, score-cost, dev-set failure breakdown
(Figures 4-6; Figures 1-3 are case evidence). Entry: Kaggle Writeups, GitHub
link in Project Links, SHA at top; disclose local model/judge (Section 7).
This is a verification-first harness for Physical-Engineering's Last Exam
(ple-harness-v2, forked from the kit's plan-verify sample, Apache-2.0):
artefacts are generated, then checked against an explicit constraint register
and independent checker before packaging. It adds MCP tools, a
civil/structural checklist, a checker gate, forced recomputation, and a
token/cost budget (harness/README.md). Section 3 is the
fully audited worked example.

## 2. Approach and harness architecture

Architecture: serve.py runs the planner, worker and
verifier loop; planner/verifier are read-only (bash + read_file).
mcp_client.py provides lazy per-server MCP clients over
taskbridge.py (kit protocol), exposing mcp_list_tools and
mcp_call with catalog summaries capped at 8,000 chars and clipped
results. submission.yaml declares name ple-harness-v2 and
model_api google-cloud/gemini-3.8-flash, installed with uv on
Python 3.12; serve entry is /opt/harness/venv/bin/python serve.py.

Routing/failure handling: the worker must run the checker (run_checker.py,
injected by local_eval.py) and fix failing items before its final
summary; the verifier passes only on an empty failing list, each failure
becoming a numbered gap. MCP failures return as error strings, so the run
continues without that server. Token budgets default to 6,000,000 input /
8,000,000 total per task, forcing wrap-up when reached. Retry/timeout
(serve.py, read 2026-12-16): OpenAI client max_retries=5, timeout=1800 s
(line 97); recover() (lines 391-425) retries only on no-HTTP-answer or
408/409/429/>=500, waiting RETRY_WAITS=(5,15,30,60,120) s (line 56, at most
5 long-backoff retries/step, capped at wrap-up); other statuses re-raise.
A 400 context-overflow shortens the oldest half of tool results to 1,000
chars (CUT_KEEP). Empty/cut-off replies get at most MAX_NUDGES=3 nudges;
MAX_FIX_ROUNDS=2; WRAP_UP_SEC=240 s, MIN_STEP_SEC=120 s, planner share 0.10,
check share 0.25, RESULT_CHARS=20,000, MAX_OUTPUT_TOKENS default 32,000.
Tool-side: taskbridge timeout 120 s clamped to 1..600 s (MAX_TIMEOUT_SEC=600),
MCP timeout 300 s, read cap 10 MB; run_checker VERIFY=3600 s, DC=900 s,
PAPER=1200 s; timeouts are checker errors, not silent passes.

![Figure 4 alt text: architecture diagram of ple-harness-v2 showing submission.yaml launching serve.py, its planner-worker-verifier loop calling the model API, taskbridge Session, MCP pool and run_checker, with local_eval shown dashed as local-only.](figures/ple-1020-fig4-architecture.png)

**Figure 4 (Section 2).** Harness architecture drawn from an AST scan of the
local sources (serve.py, taskbridge.py, mcp_client.py, run_checker.py,
local_eval.py): solid arrows are the submission path, dashed arrows are
local evaluation only. (Structure data file not included in this package.)

Design principle evidenced by the audited case study: optimisation is
never accepted on cost alone. A cheaper candidate that weakens a
constructability margin is kept as an alternative, not promoted, until
the residual subjective-judging risk is explicitly accepted (Section 6).

## 3. Case study: foundation strategy (audited package)

The audited package covers 36 foundations (6 pads, F1-F5/W1) and ships
six files: foundation_geometry.json, ground_improvement_plan.json,
foundation_schedule.xlsx, foundation_feasibility_matrix.md,
constraint_register.xlsx, and design_basis.md. Pads P1/P2/P4/P6 use
improved spread foundations; P3/P5 use spread foundations. The ground
improvement plan (819 bytes, byte-identical in both candidates) specifies
2 rigs, mobilisation of $80,000, improved pads P1/P2/P4/P6, and pier
diameter 30 in. The constraint register contains 96 data rows with 96
unique requirement IDs (90 HARD, 6 SOFT), no duplicates and no empty
cells. The design basis records a settlement ratio of 0.974 and an
angular distortion of 1/663 (as cited in the 09:40 audit).

Design method (BV design_basis.md in the submitted package):
governing criteria are BOD Rev.3 and the cited UFC/UFGS/FHWA documents,
with superseded sources explicitly set aside. Frost depth 42 in
(AFI 556 degree F-days, 1981-2010). Bearing uses the least of Vesic,
Hansen and Meyerhof, FS 3.5/3.0/2.5 by occupancy. Settlement limit
1 in, angular distortion 1/500; design maxima 0.974 in and 1/663.
Rammed aggregate piers are 30 in diameter, ns=10, Ra at least 0.33,
top-of-pier stress at most 18,000 psf. Sliding FS minimum 2.59
(governing 2.0), uplift FS minimum 3.00. Each pad was optimised
independently for spread-only versus improved at project unit prices,
then combined with rig mobilisation $40,000 per rig, at most 2 pads
per rig: P1/P2/P4/P6 improved, P3/P5 spread, 2 rigs, $80,000.

![Figure 1 alt text: bar chart of settlement in inches for all 36 BV foundations grouped by pad, with a reference line at the 0.974 inch design maximum, below the 1 inch limit.](figures/ple-1010-fig1-settlement.png)

**Figure 1 (Section 3).** BV settlement for all 36 foundations
(0.4902-0.9744 in; plotted from foundation_geometry.json;
source CSV not included in this package), against the 0.974 in design maximum and 1 in limit.

![Figure 2 alt text: scatter plot of net bearing pressure against allowable net bearing pressure for 36 BV foundations, all points below the equality line, maximum ratio 0.9971.](figures/ple-1010-fig2-bearing.png)

**Figure 2 (Section 3).** BV net bearing pressure versus allowable
(36 foundations, maximum q_net/q_allow 0.9971); every point lies below the
equality line, so bearing governs nowhere beyond capacity.

## 4. Verification method

Verification is layered. First, package-internal consistency: geometry
versus schedule fields (B/L/thickness/bar_size/bar_spacing/fc/max_wcm)
showed 0 mismatches across all 36 foundations in both candidates;
register, feasibility matrix, and design basis agree with the geometry;
placeholder/secret scanning found 0 hits. Second, an independent checker
re-run (09:30 round) reproduced both candidates' scores exactly, with
0 failing families. Third, a gate audit (09:40 round) re-checked
document/number consistency, missing items, deadline, identity
verification, and spacing risk without re-running the checker.

Checker identity: the task's tests/verify.py, run through a local
replica. The local judge is gemini-3.5-flash-lite and is explicitly
labelled APPROXIMATE; the official judge is claude-opus-5-5, so local
scores are a relative signal, not the official score. Paper re-score
is applied (official-equivalent reward), distinct from grader
combined_score.

## 5. Results

| Metric | BV (selected, conservative) | CA (rejected alternative) |
|---|---|---|
| Cost (grader re-pricing) | $412,253.61 | $412,250.28 |
| Paper score | 0.874776 | 0.874784 |
| Grader score | 0.934095 | 0.934099 |
| Minimum bar spacing | 6.148 in | 4.664 in |
| Families F24/F05/F06/D2/F14 | 4/4 each | 4/4 each |
| mean_p; hard/physical/full | 1.0; 1.0/1.0/1.0 | 1.0; 1.0/1.0/1.0 |
| Objective (gated) | 0.890158 | 0.890165 |
| Precision/recall/rows | 1.0/1.0/96 | 1.0/1.0/96 |

Geometry campus totals are $412,251.55 (BV) and $412,248.63 (CA); the
roughly $2 difference from grader re-pricing is a costing-basis
difference, present in both candidates, not a document error.

Local harness evidence (v1 smoke run, gemini-3.5-flash-lite):
4/4 tasks end to end, 394 calls, about 11.4M input tokens. Paper:
frame-extension-method 0.1665 (grader 0.0466), foundation-strategy
v1 re-grade 0.078125 (grader 0.0159), eor-review-corrections not
re-graded, data-center-site-model 0.0 (GEOMETRY_INVALID). Later
real-task scores also remain low (Q1 frame 0.2344, foundation 0.175,
eor 0.0204; Q2 0 valid score, per kaggle-ple-prep-2026-12-13.md).
No frozen v2 real-host run numbers are claimed here: the scores above
are the measured v1/local results, and final performance remains to be
established on the official evaluation host.

![Figure 5: BV $412,253.61 paper 0.874776 vs CA $412,250.28 paper 0.874784; dev v1 paper vs input tokens.](figures/ple-1050-fig5-score-cost.png)

**Figure 5 (score-cost).** BV (selected) $412,253.61/paper 0.874776 vs CA $412,250.28/0.874784 (saving $3.33, +0.000008). Dev v1: frame 0.1665/1.71M tokens, foundation 0.078125/3.35M, data-center 0.0/2.93M, eor not re-graded/4.43M; 4/4, 394 calls, ~11.4M input tokens.

![Figure 6: dev v1 paper frame 0.1665, foundation 0.078125, eor no score, data-center 0.0; frame families at 0 15/29, CA <6in 12/36, BV 0/36.](figures/ple-1050-fig6-failure-breakdown.png)

**Figure 6 (failure breakdown).** 4/4 v1 tasks completed, but frame 0.1665 (verifier PASS), foundation 0.078125, eor not re-graded, data-center 0.0 GEOMETRY_INVALID; 15/29 frame families scored 0; CA 12/36 below 6 in (4/36 below 5 in) vs BV 0/36.

## 6. Risk decision: BV selected, CA rejected

CA saves only $3.33 vs BV (0.0008%), paper +0.000008, grader +0.000004, all
32 families passing. The cost is spacing: CA minimum 4.664 in, 12 of 36
locations below 6 in, 4 below 5 in; BV minimum 6.148 in, 0 below 6 in. Local
F14 enforces only bar_size >= 4 and bar_spacing_in <= 12.0 (no minimum-spacing
gate), so CA passes every hard check. Residual risk is subjective: an
official judge could penalise sub-6 in constructability, and one family
deduction would far outweigh $3.33 (objective +0.000007). BV was therefore
selected and CA rejected, forgoing the $3.33 saving. Both packages remain
hash-locked for audit (Section 7).

![Figure 3 alt text: paired comparison of BV and CA showing near-identical cost, 412253.61 versus 412250.28 dollars, but minimum bar spacing 6.148 inches for BV versus 4.664 inches for CA against a 6 inch reference line.](figures/ple-1010-fig3-bv-vs-ca.png)

**Figure 3 (Section 6).** BV versus CA: cost differs by only $3.33
($412,253.61 vs $412,250.28) while minimum bar spacing drops from 6.148 in
(BV, selected) to 4.664 in (CA, rejected), crossing the 6 in
constructability reference.

Because CA was rejected, no constructability justification for sub-6 in
spacing is relied upon: the selected BV package keeps minimum bar spacing
at 6.148 in, above the 6 in reference.

## 7. Reproducibility and repository freeze

Reproduction (harness/README.md): `cd harness && .venv/bin/python
local_eval.py --task frame-extension-method --timeout 3600` (copies
task to runs/<task>/workdir, starts serve.py, tries tests/verify.py).
The repository URL and frozen 40-character commit SHA are inserted at
the top of this Writeup at freeze time, taken from the repository itself,
and re-verified before submission.

Environment: Python 3.12 (submission.yaml uv venv);
requirements.txt pins openai==3.26.1 and websockets==15.0.1.
Stage 2 model_api is google-cloud/gemini-3.8-flash; locally the judge
gemini-3.5-flash-lite was used via a runtime key file. No secret values
are stated here; keys are injected at runtime and never stored in the
repository (harness/README.md).

The two audited candidate packages are hash-locked:
BV ple_submission_0810_probeBV.zip, 32,418 bytes, sha256
21043167672047da07d3cf32f6f91da87527cf069875e25f97be5c67f235621a;
CA ple_submission_0900_probeCA.zip, 32,432 bytes, sha256
2932893afdeb829011d0c3b78abcf5fede950ca14630853c87bbfcd0385d2a48.

## 8. Limitations and known gaps

The foundation package itself is complete (6 files, no missing items,
no placeholders). This Writeup is final except for the repository URL
and frozen commit SHA inserted at freeze; commit re-verification and a
final zero-secret-leak scan are part of that freeze step (Section 9).
Real-task performance (Section 5) is the main weakness.
Several optimisation directions were tested and falsified or closed
(spacing, settlement margin, thickness selection, and the candidates
rejected in the 09:30 inventory); they are not re-opened without new
mechanism evidence.

Current limitations (local evidence): Docker is not
installable on this VM, so full 29-task runs and kit check need an
eval machine; the MCP client is unit-tested against a mock server only
and has not talked to a real task MCP server; rubric/checks-judge
grading needs the official judge.

## 9. Submission checklist and deadline

Deadline: 2027-01-06 07:59 CST (2027-01-05 23:59 UTC); one submission
per team. Internal schedule: freeze by 2027-01-03, submit by 2027-01-05
to leave margin. Identity verification: a one-time Persona verification was completed on
2026-12-12, which may cover the submission gate, but this is unconfirmed;
if the submission page still prompts, the team captain completes it
personally. No identity verification, payment, card binding, upload, or
external submission is performed in preparing this Writeup.

Freeze verification (a pre-freeze secret scan of the frozen tree on
2026-12-16 found 0 hits): confirm (1) the SHA at the Writeup top equals
the frozen repository commit, (2) Writeup numbers and figures equal the
frozen package, (3) the submitted candidate is the selected BV, and
(4) a zero-secret re-scan of the frozen tree passes; stop on any
mismatch.
