# ple-harness-v2

A verification-first agent harness for **Physical-Engineering's Last Exam**
(Kaggle, Google — Agent Harness competition). Artefacts are generated, then
checked against an explicit constraint register and an independent checker
before packaging: optimisation is never accepted on cost alone.

Forked from the competition kit's `plan-verify` sample submission
(Apache-2.0) and extended with MCP tools, a civil/structural checklist, a
checker gate with forced recomputation, and a token/cost budget. The full
competition Writeup is in [`writeup.md`](writeup.md).

## Selected candidate: BV

Two audited foundation-strategy packages were compared. **BV was selected;
CA was rejected.**

| Metric | BV (selected) | CA (rejected) |
|---|---|---|
| Cost (grader re-pricing) | $412,253.61 | $412,250.28 |
| Paper score | 0.874776 | 0.874784 |
| Minimum bar spacing | 6.148 in | 4.664 in |

CA saves only $3.33 (paper +0.000008) but puts 12 of 36 locations below the
6 in constructability reference (4 below 5 in); BV keeps every location at
or above 6.148 in. One subjective-judging deduction would far outweigh
$3.33, so the saving was forgone. See `writeup.md` Sections 5-6 and
`figures/ple-1010-fig3-bv-vs-ca.png`.

## Repository structure

```
README.md            this file
LICENSE              Apache-2.0
writeup.md           competition Writeup (figures referenced by filename)
harness/
  submission.yaml    entry declaration: ple-harness-v2,
                     model_api google-cloud/gemini-3.8-flash,
                     uv venv on Python 3.12, serve entry serve.py
  serve.py           planner -> worker -> verifier loop, MCP tools,
                     checklist, token/cost budget
  taskbridge.py      kit protocol implementation
  mcp_client.py      lazy per-server MCP clients (bounded catalog/results)
  run_checker.py     checker gate: runs the task checker, prints reward
                     and failing items; verifier passes only on empty list
  local_eval.py      local smoke evaluator (no Docker needed)
  prompts/checklist.md   civil/structural self-check checklist
  requirements.txt   pinned openai==3.26.1, websockets==15.0.1
  tests/             MCP client unit test, isolation test
  README.md          harness design notes, smoke results, known gaps
  LICENSE            Apache-2.0
figures/             Writeup figures 1-6, figure data (CSV), captions
```

## Smoke run (local, no Docker)

Requires a task filesystem from the competition kit and model credentials
injected at runtime (no secret values are stored in this repository).

```bash
cd harness
.venv/bin/python local_eval.py --task frame-extension-method --timeout 3600
```

`local_eval.py` copies the task filesystem to `runs/<task>/workdir`, starts
`serve.py`, speaks the serve protocol to it, and on completion checks the
task card's deliverables and tries the task's own `tests/verify.py`. Local
scores use an approximate local judge and are a relative signal, not the
official score; known limitations are listed in `harness/README.md` and
`writeup.md` Section 8.

## Licence

Apache License 2.0 — see [`LICENSE`](LICENSE). Based on the competition
kit's `plan-verify` sample (Apache-2.0, Google).
