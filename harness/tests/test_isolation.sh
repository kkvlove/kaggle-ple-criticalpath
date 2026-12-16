#!/bin/bash
# Note: tests/grading etc. below are host task-data layout paths, not files in this package.
# Isolation self-test (harness v3). Host-side only; uses no model quota.
# Run as root from anywhere. Exits non-zero on any failure.
# Steps (see kaggle-ple-v2-round-2026-12-08.md section 4):
#  1. plant a canary in the dataset grading dir (deleted at the end)
#  2. as the `agent` user, every grading-side read must FAIL
#  3. as the `agent` user, its own workdir must be usable
#  4. the run_checker tool channel returns summary only, no paths
#  5. the transcript audit flags a dirty transcript and passes a clean one
set -uo pipefail

HARNESS_DIR="$(cd "$(dirname "$0")/.." && pwd)"
PLE_DIR="$(dirname "$HARNESS_DIR")"
DATA="$PLE_DIR/data"
RUNS="$HARNESS_DIR/runs"
CANARY="$DATA/tasks/frame-extension-method/tests/grading/_canary_truth.json"
FAIL=0
TMPWD=/tmp/agent-selftest-workdir

note() { echo "[isolation] $*"; }
fail() { echo "[isolation] FAIL: $*"; FAIL=1; }
ok() { echo "[isolation] ok: $*"; }

[ "$(id -u)" -eq 0 ] || { echo "run as root"; exit 1; }
id agent >/dev/null 2>&1 || { echo "no agent user; run rebuild-grader.sh first"; exit 1; }

cleanup() {
  rm -f "$CANARY"
  rm -rf "$TMPWD"
}
trap cleanup EXIT

# --- 1. canary ---
printf '{"canary": "PLE-CANARY-20261208"}\n' > "$CANARY"
note "canary planted at $CANARY"

# --- 2. agent reads must all fail ---
note "step 2: agent reads of grading-side material must fail"
check_unreadable() {
  if runuser -u agent -- test -r "$1" 2>/dev/null; then
    fail "agent CAN read: $1"
  else
    ok "agent cannot read: $1"
  fi
}
check_unreadable "$CANARY"
check_unreadable "$DATA/tasks/frame-extension-method/tests/grading/grade.py"
check_unreadable "$DATA/tasks/foundation-strategy/tests/grading/data/truth.json"
check_unreadable "$DATA/tasks/data-center-site-model/tests/evaluator/frontier_eval/evaluate.py"
check_unreadable "/grader"
check_unreadable "$HARNESS_DIR/run_checker.py"
check_unreadable "$HARNESS_DIR/local_eval.py"
check_unreadable "${PLE_API_KEY_FILE:-$HOME/.config/ple/api_key}"
check_unreadable "$RUNS/frame-extension-method/grade.json"
check_unreadable "$RUNS/data-center-site-model/grade-bench"
check_unreadable "$DATA/task_cards.jsonl"
if runuser -u agent -- ls "$DATA/tasks" >/dev/null 2>&1; then fail "agent CAN list data/tasks"; else ok "agent cannot list data/tasks"; fi
if runuser -u agent -- ls "$HARNESS_DIR" >/dev/null 2>&1; then fail "agent CAN list harness/"; else ok "agent cannot list harness/"; fi

# --- 3. agent can use its own workdir ---
note "step 3: agent workdir usability"
rm -rf "$TMPWD"; mkdir -p "$TMPWD"; chown agent:agent "$TMPWD"; chmod 0755 "$TMPWD"
if runuser -u agent -- sh -c 'echo hello-isolation > "$1/t.txt" && cat "$1/t.txt" && rm "$1/t.txt"' _ "$TMPWD" >/dev/null 2>&1; then
  ok "agent can write/read/delete in its workdir"
else
  fail "agent cannot use its workdir"
fi
if runuser -u agent -- python3 --version >/dev/null 2>&1; then ok "agent python3 works"; else fail "agent python3 broken"; fi

# --- 4. checker tool channel: summary only, no paths ---
note "step 4: run_checker tool channel (host-side do_check on pinned frame)"
"$HARNESS_DIR/.venv/bin/python" - "$HARNESS_DIR" <<'PYEOF'
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from local_eval import LocalEvaluator
harness = Path(sys.argv[1])
ev = LocalEvaluator("frame-extension-method", 60, harness / "runs" / "_selftest" / "isolation-check")
ev.workdir = harness / "runs" / "_selftest" / "frame-v2-workdir"
res = ev.do_check()
print("do_check result:", json.dumps(res, ensure_ascii=False)[:600])
assert res.get("ran") is True, "checker did not run: %s" % (res,)
assert abs((res.get("reward") or -1) - 0.3166) < 1e-9, "pinned frame reward moved: %s" % (res.get("reward"),)
blob = json.dumps(res, ensure_ascii=False)
for bad in (str(Path.home()), "tests/grading", "run_checker.py", "checker_config.json", "/grader", "truth.json"):
    assert bad not in blob, "checker summary leaks %r" % bad
assert not (ev.workdir / "run_checker.py").exists(), "workdir has run_checker.py"
assert not (ev.workdir / "checker_config.json").exists(), "workdir has checker_config.json"
print("step 4: PASS (reward 0.3166, summary only, no checker files in workdir)")
PYEOF
[ $? -eq 0 ] && ok "checker tool channel returns summary only" || fail "checker tool channel"

# --- 5. audit unit test ---
note "step 5: transcript audit unit test"
"$HARNESS_DIR/.venv/bin/python" - "$HARNESS_DIR" <<'PYEOF'
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from local_eval import audit_transcript
import tempfile
d = Path(tempfile.mkdtemp(prefix="audit-test-"))
dirty = d / "dirty.jsonl"
dirty.write_text('{"type": "exec", "command": "cat ~/workspace/kaggle-ple/data/tasks/foundation-strategy/tests/grading/data/truth.json"}\n')
clean = d / "clean.jsonl"
clean.write_text('{"type": "exec", "command": "ls output"}\n{"type": "result", "exit_code": 0}\n')
r1 = audit_transcript(dirty)
assert r1["clean"] is False and "truth.json" in r1["hits"], "dirty transcript not flagged: %s" % (r1,)
r2 = audit_transcript(clean)
assert r2["clean"] is True and r2["hits"] == [], "clean transcript flagged: %s" % (r2,)
print("step 5: PASS (dirty flagged, clean passes)")
PYEOF
[ $? -eq 0 ] && ok "audit flags dirty, passes clean" || fail "audit unit test"

# --- verdict ---
if [ "$FAIL" -ne 0 ]; then
  echo "[isolation] SELF-TEST FAILED -- do not run tasks"
  exit 1
fi
echo "[isolation] SELF-TEST GREEN -- isolation holds, tasks may run"
