#!/usr/bin/env python3
# Note: host/task-layout paths cited in comments (e.g. tests/verify.py, paper_score.py) are not files in this package.
"""Run a task's own checker against a workdir (harness v2).

Local mode: the worker or verifier (or ``local_eval.py`` after a run) runs
``python3 run_checker.py`` from the task workdir. The script finds the task's
deliverable, refreshes ``/grader`` from the dataset copy of ``tests/grading``,
runs the task's own ``tests/verify.py`` (or, for ``data-center-site-model``,
``frontier_eval/evaluate.py``), applies the task's ``paper_score.py`` where
one exists (the official ``tests/test.sh`` step: the leaderboard reward is
the paper re-score, not the grader's own ``combined_score``), and prints a
human-readable summary plus one JSON line with the failing items.

Exit codes: 0 = the checker ran and produced a grade; 1 = it could not run
(usage error, no deliverable, grader failure); 2 = it ran but the grade is
missing/invalid; 3 = checker unavailable in this environment (no dataset
``tests/`` on this host). In the real Docker evaluation the graders live
only in the verifier container and the harness never sees them (kit
``eval/README.md``: "Your harness never sees the graders"), so there the
checker is unavailable by design and the equivalent mechanism is the
official post-hoc grading (``tests/test.sh`` -> ``verify.py`` ->
``paper_score.py``) in the verifier container. A PASS claimed without a
checker grade is invalid; an agent that finds exit code 3 must say
"checker unavailable" in its summary, never "checker passed".

The dataset under ``--data`` is only ever read, never modified (``/grader``
is a copy). The Gemini key file, when used as the approximate local judge
for ``checks-judge`` tasks, is read at runtime and never printed.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
GEMINI_JUDGE_MODEL = "gemini-3.5-flash-lite"
KEY_FILE = Path(os.environ.get("PLE_API_KEY_FILE",
                               Path.home() / ".config" / "ple" / "api_key"))
GRADER_VENV_PY = Path("/usr/local/lib/ple-grader-venv/bin/python")
GRADER_WRAPPER_PY = Path("/usr/local/bin/python")
VERIFY_TIMEOUT = 3600
DC_TIMEOUT = 900
PAPER_TIMEOUT = 1200


def strip_container_root(path: str) -> str:
    for prefix in ("/filesystem/", "/app/files/"):
        if path.startswith(prefix):
            return path[len(prefix):]
    if path in ("/filesystem", "/app/files"):
        return ""
    return path.lstrip("/")


def load_card(data_dir: Path, task_id: str) -> dict:
    for line in open(data_dir / "task_cards.jsonl"):
        row = json.loads(line)
        if row.get("task_id") == task_id:
            return row
    raise SystemExit(f"task {task_id!r} not in task_cards.jsonl")


def load_config(script_dir: Path, cwd: Path) -> dict:
    for cand in (script_dir / "checker_config.json", cwd / "checker_config.json"):
        try:
            return json.loads(cand.read_text())
        except (OSError, ValueError):
            continue
    return {}


def resolve(task_id, data_dir, workdir_root, dc_venv, script_dir, cwd):
    cfg = load_config(script_dir, cwd)
    task_id = task_id or os.environ.get("PLE_TASK_ID") or cfg.get("task")
    data_dir = Path(data_dir or os.environ.get("PLE_DATA_DIR")
                    or cfg.get("data_dir") or (script_dir / ".." / "data"))
    workdir_root = Path(workdir_root or os.environ.get("PLE_WORKDIR")
                        or cfg.get("workdir_root") or cwd)
    # Absolute paths: verify.py runs with cwd=tests/, so a relative data
    # dir would resolve against the wrong directory.
    data_dir = data_dir.resolve()
    workdir_root = workdir_root.resolve()
    dc_venv = Path(dc_venv or os.environ.get("PLE_DC_GRADER_VENV")
                   or cfg.get("dc_venv") or (script_dir / ".dc-grader-venv"
                                             / "bin" / "python"))
    return task_id, data_dir, workdir_root, dc_venv, cfg


def find_deliverable(card: dict, workdir_root: Path):
    """(container path, local path) of the first existing deliverable."""
    for path in card.get("deliverables") or []:
        target = workdir_root / strip_container_root(path)
        if target.exists():
            return path, target
    return None, None


def refresh_grader(task_dir: Path, log: list[str]) -> bool:
    """Copy tests/grading -> /grader (verifier-container layout), root only."""
    src = task_dir / "tests" / "grading"
    if not src.is_dir():
        log.append("no tests/grading to refresh /grader from")
        return False
    if os.geteuid() != 0:
        log.append("/grader refresh skipped: not root")
        return False
    grader = Path("/grader")
    shutil.rmtree(grader, ignore_errors=True)
    shutil.copytree(src, grader)
    (grader / "logs").mkdir(parents=True, exist_ok=True)
    # Isolation (v3): /grader must be readable by the `grader` user
    # (paper_score runs as grader) but by nobody else -- the agent must
    # never read grading code. The old `chmod -R a+rX /grader` left it
    # world-readable after every grade.
    shutil.chown(grader, user="root", group="grader")
    os.chmod(grader, 0o750)
    for root, dirs, files in os.walk(grader):
        for d in dirs:
            p = Path(root) / d
            shutil.chown(p, user="root", group="grader")
            os.chmod(p, 0o750)
        for f in files:
            p = Path(root) / f
            shutil.chown(p, user="root", group="grader")
            os.chmod(p, 0o640)
    try:
        shutil.chown(grader / "logs", user="grader", group="grader")
    except Exception as exc:  # noqa: BLE001 - non-fatal
        log.append(f"chown /grader/logs failed: {exc}")
    os.chmod(grader / "logs", 0o770)
    log.append(f"refreshed /grader from {src}")
    return True


def extract_failing(grade: dict) -> list[str]:
    """Failing check families / constraints, from any grader's grade.json."""
    failing: list[str] = []
    metrics = grade.get("metrics") or {}
    # DC-style: report layers with errors, failed_constraints, gate_errors.
    report = metrics.get("report") or {}
    for layer in (report.get("layers") or {}).values():
        if isinstance(layer, dict):
            for err in layer.get("errors") or []:
                failing.append(f"{err.get('check')}: {err.get('detail')}")
    for c in metrics.get("failed_constraints") or []:
        failing.append(f"constraint failed: {c}")
    for g in metrics.get("gate_errors") or []:
        failing.append(f"gate: {g}")
    if metrics.get("verdict") and metrics.get("verdict") != "FEASIBLE":
        failing.append(f"verdict: {metrics.get('verdict')}")
    # Generic aggregate rates (foundation/eor-style flat metrics): any
    # pass/compliance/recall rate below 1.0 is an un-passed item.
    if metrics.get("valid") is not None and float(metrics.get("valid") or 0) <= 0:
        failing.append("valid: 0 (deliverable unusable)")
    if metrics.get("exec_status") and metrics.get("exec_status") != "ok":
        failing.append(f"exec_status: {metrics.get('exec_status')}")
    rate_keys = [k for k in metrics
                 if not k.startswith("mean_")
                 and re.search(r"(pass_rate|full_compliance|parseable_rate|"
                               r"register_recall|register_precision)", k)]
    for k in sorted(rate_keys):
        v = metrics.get(k)
        if isinstance(v, (int, float)) and v < 1.0:
            failing.append(f"{k}: {v} (of 1.0)")
    # verify.py-style: per-family pass rates + per-item failed families.
    subs = [v for v in metrics.values() if isinstance(v, dict)]
    for sub in subs:
        rates = sub.get("per_family_pass_rate") or {}
        for fam, rate in sorted(rates.items()):
            if isinstance(rate, (int, float)) and rate < 1.0:
                failing.append(f"{fam}: pass rate {rate}")
        items = sub.get("items") or []
        n_fail = sum(1 for it in items if it.get("failed_families"))
        if items and n_fail:
            failing.append(f"{n_fail}/{len(items)} items have failed families")
    # Deduplicate, keep order.
    seen, out = set(), []
    for f in failing:
        if f not in seen:
            seen.add(f)
            out.append(f)
    return out


def run_paper_score(task_dir: Path, grade_out: Path, sub_path: Path,
                    out_dir: Path, log: list[str]) -> dict | None:
    """Replicate tests/test.sh's paper step; returns the paper record or None.

    The `score` half runs as the `grader` user, which cannot traverse this
    workspace (root-only 0770 dirs), so everything it reads is staged into a
    grader-readable temp dir first: a copy of paper_score.py, the verifier
    dir (grade.json) and a copy of the submission zip. The `apply` half
    runs as root against the real grade.json. The staging dir is 0750
    root:grader (never world-readable -- the agent must not read it).
    """
    paper = task_dir / "tests" / "paper_score.py"
    if not paper.exists():
        return None
    paper_json = out_dir / "paper_score.json"
    venv_py = str(GRADER_VENV_PY if GRADER_VENV_PY.exists()
                  else GRADER_WRAPPER_PY if GRADER_WRAPPER_PY.exists()
                  else sys.executable)
    stage = Path(tempfile.mkdtemp(prefix="paper_score_"))
    shutil.chown(stage, user="root", group="grader")
    os.chmod(stage, 0o750)
    stage_paper = stage / "paper_score.py"
    shutil.copyfile(paper, stage_paper)
    shutil.chown(stage_paper, user="root", group="grader")
    os.chmod(stage_paper, 0o640)
    vdir = stage / "verifier"
    vdir.mkdir()
    shutil.chown(vdir, user="root", group="grader")
    os.chmod(vdir, 0o750)
    shutil.copyfile(grade_out, vdir / "grade.json")
    shutil.chown(vdir / "grade.json", user="root", group="grader")
    os.chmod(vdir / "grade.json", 0o640)
    (vdir / "submission").mkdir()
    shutil.chown(vdir / "submission", user="root", group="grader")
    os.chmod(vdir / "submission", 0o750)
    staged_sub = vdir / "submission" / "submission.zip"
    shutil.copyfile(sub_path, staged_sub)
    shutil.chown(staged_sub, user="root", group="grader")
    os.chmod(staged_sub, 0o640)
    score_cmd = ["runuser", "-u", "grader", "--", "env", "-i",
                 "PATH=/usr/local/bin:/usr/bin:/bin", "HOME=/tmp",
                 "TMPDIR=/tmp", venv_py, "-I", "-B", str(stage_paper),
                 "score", "--verifier", str(vdir),
                 "--submission", str(staged_sub), "--grader-dir", "/grader"]
    try:
        proc = subprocess.run(score_cmd, capture_output=True, text=True,
                              timeout=PAPER_TIMEOUT)
    except (subprocess.TimeoutExpired, OSError) as exc:
        log.append(f"paper_score score failed to run: {exc}")
        return None
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    if proc.returncode != 0:
        log.append("paper_score score failed: "
                   + (proc.stderr.strip() or proc.stdout.strip())[-500:])
        return None
    try:
        paper_json.write_text(proc.stdout.strip())
        record = json.loads(proc.stdout.strip())
    except ValueError:
        log.append("paper_score score printed no JSON")
        return None
    apply_cmd = [sys.executable, "-I", "-B", "-S", str(paper), "apply",
                 "--result", str(paper_json), "--grade", str(grade_out)]
    try:
        proc = subprocess.run(apply_cmd, capture_output=True, text=True,
                              timeout=PAPER_TIMEOUT)
    except (subprocess.TimeoutExpired, OSError) as exc:
        log.append(f"paper_score apply failed to run: {exc}")
        return None
    if proc.returncode != 0:
        log.append("paper_score apply failed: "
                   + (proc.stderr.strip() or proc.stdout.strip())[-500:])
        return None
    log.append(f"paper re-score applied: reward {record.get('reward')} "
               f"(grader {record.get('grader_reward')})")
    return record


def judge_env(task_dir: Path, log: list[str]) -> dict:
    """Env for verify.py; Gemini as the approximate local judge when the
    task needs one and no JUDGE_* env is set (official judge: claude-opus-5-5)."""
    env = dict(os.environ)
    verify = task_dir / "tests" / "verify.py"
    needs_judge = False
    try:
        needs_judge = "LLM_JUDGE = True" in verify.read_text()
    except OSError:
        pass
    if not needs_judge:
        return env, None
    if not env.get("JUDGE_BASE_URL"):
        if KEY_FILE.exists():
            env["JUDGE_BASE_URL"] = GEMINI_BASE_URL
            env["JUDGE_API_KEY"] = KEY_FILE.read_text().strip()
            env["JUDGE_MODEL"] = GEMINI_JUDGE_MODEL
            log.append("judge: gemini-3.5-flash-lite via local key file "
                       "(APPROXIMATE judge; official judge is claude-opus-5-5)")
        else:
            log.append("judge needed but no JUDGE_BASE_URL and no key file")
            return env, None
    return env, env.get("JUDGE_MODEL", "claude-opus-5-5")


def grade_with_verify(task_id: str, task_dir: Path, sub_path: Path,
                      out_dir: Path, timeout: int, log: list[str]) -> dict:
    verify = task_dir / "tests" / "verify.py"
    refresh_grader(task_dir, log)
    env, judge_model = judge_env(task_dir, log)
    needs_judge = "LLM_JUDGE = True" in verify.read_text()
    grade_out = out_dir / "grade.json"
    proc = subprocess.run(
        [sys.executable, str(verify), "--submission", str(sub_path),
         "--out", str(grade_out)],
        capture_output=True, text=True, timeout=timeout,
        cwd=str(task_dir / "tests"), env=env)
    if not grade_out.exists():
        return {"ran": False,
                "why": f"verify.py rc={proc.returncode} and no grade.json",
                "tail": (proc.stderr + proc.stdout)[-2000:]}
    grade = json.loads(grade_out.read_text())
    result = {"ran": True, "method": "tests/verify.py (local replica)",
              "grader_reward": grade.get("reward"),
              "reward": grade.get("reward"), "grade": grade,
              "judge_model": judge_model if needs_judge else None}
    record = run_paper_score(task_dir, grade_out, sub_path, out_dir, log)
    if record is not None:
        grade = json.loads(grade_out.read_text())  # apply rewrote reward
        result["grade"] = grade
        result["reward"] = grade.get("reward")
        result["paper"] = record
    result["failing"] = extract_failing(grade)
    return result


def grade_dc(task_id: str, task_dir: Path, sub_path: Path, out_dir: Path,
             dc_venv: Path, timeout: int, log: list[str]) -> dict:
    evaluator = task_dir / "tests" / "evaluator"
    if not (evaluator / "frontier_eval" / "evaluate.py").exists():
        return {"ran": False, "why": "no tests/verify.py and no DC evaluator"}
    bench = out_dir / "grade-bench"
    if bench.exists():
        shutil.rmtree(bench)
    shutil.copytree(evaluator, bench)
    # Isolation (v3): grade-bench holds the evaluator's reference data and
    # the task definition -- root-only. The old copytree left it
    # world-readable, which let the agent read instance.json and call
    # geobench.verify directly.
    for root, dirs, files in os.walk(bench):
        for d in dirs:
            os.chmod(Path(root) / d, 0o700)
        for f in files:
            os.chmod(Path(root) / f, 0o600)
    os.chmod(bench, 0o700)
    (bench / "submission").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(sub_path, bench / "submission" / "model.ifc")
    os.chmod(bench / "submission" / "model.ifc", 0o600)
    py = str(dc_venv if dc_venv.exists() else sys.executable)
    if not dc_venv.exists():
        log.append(f"DC grader venv missing at {dc_venv}; fell back to "
                   f"{sys.executable} (ifcopenshell may be missing)")
    proc = subprocess.run(
        [py, str(bench / "frontier_eval" / "evaluate.py"),
         str(bench / "submission" / "model.ifc")],
        capture_output=True, text=True, timeout=timeout, cwd=str(bench))
    metrics_file = bench / "metrics.json"
    if not metrics_file.exists():
        return {"ran": False,
                "why": f"evaluate.py rc={proc.returncode} and no metrics.json",
                "tail": (proc.stderr + proc.stdout)[-2000:]}
    metrics = json.loads(metrics_file.read_text())
    grade = {"task_id": task_id, "reward": metrics.get("combined_score"),
             "method": "frontier_eval/evaluate.py (local replica, "
                       "ifcopenshell from .dc-grader-venv, not the pinned "
                       "0.8.5 wheels)",
             "metrics": metrics}
    (out_dir / "grade.json").write_text(json.dumps(grade, indent=2))
    return {"ran": True,
            "method": grade["method"],
            "grader_reward": metrics.get("combined_score"),
            "reward": metrics.get("combined_score"), "grade": grade,
            "failing": extract_failing(grade)}


def main() -> int:
    ap = argparse.ArgumentParser(description="run a task's own checker")
    ap.add_argument("--task")
    ap.add_argument("--workdir", help="workdir root (default: cwd/config)")
    ap.add_argument("--data", help="dataset dir (default: ../data / config)")
    ap.add_argument("--dc-venv", help="python with ifcopenshell for DC tasks")
    ap.add_argument("--out", help="grade.json path (default: <workdir>/grade.json)")
    ap.add_argument("--grade-timeout", type=int, default=VERIFY_TIMEOUT)
    args = ap.parse_args()

    script_dir = Path(__file__).resolve().parent
    task_id, data_dir, workdir_root, dc_venv, _cfg = resolve(
        args.task, args.data, args.workdir, args.dc_venv, script_dir,
        Path.cwd())
    log: list[str] = []
    out_path = Path(args.out) if args.out else workdir_root / "grade.json"
    # Absolute: verify.py runs with cwd=tests/, so a relative --out would
    # land inside the dataset tests dir.
    out_path = out_path.resolve()
    out_dir = out_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    if not task_id:
        print("CHECKER ERROR: no task id (--task, PLE_TASK_ID, or "
              "checker_config.json)")
        return 1
    task_dir = data_dir / "tasks" / task_id
    if not task_dir.is_dir():
        print(f"CHECKER UNAVAILABLE: no dataset tests for {task_id} at "
              f"{task_dir} (in the real Docker eval the graders live only "
              "in the verifier container; the harness never sees them)")
        return 3
    try:
        card = load_card(data_dir, task_id)
    except SystemExit as exc:
        print(f"CHECKER ERROR: {exc}")
        return 1
    _container_path, sub_path = find_deliverable(card, workdir_root)
    if sub_path is None:
        print(f"CHECKER ERROR: no deliverable produced for {task_id} "
              f"(looked for {card.get('deliverables')})")
        return 1
    if sub_path.is_dir():
        zips = list(sub_path.glob("*.zip"))
        if not zips:
            print(f"CHECKER ERROR: deliverable dir has no zip: {sub_path}")
            return 1
        sub_path = zips[0]

    try:
        if (task_dir / "tests" / "verify.py").exists():
            result = grade_with_verify(task_id, task_dir, sub_path, out_dir,
                                       args.grade_timeout, log)
        else:
            result = grade_dc(task_id, task_dir, sub_path, out_dir, dc_venv,
                              DC_TIMEOUT, log)
    except subprocess.TimeoutExpired:
        print("CHECKER ERROR: checker timed out")
        return 1
    except Exception as exc:  # noqa: BLE001 - report, don't crash silently
        print(f"CHECKER ERROR: {type(exc).__name__}: {exc}")
        return 1

    result["task"] = task_id
    result["log"] = log
    checker_file = out_path.with_name(out_path.stem + ".checker.json")
    checker_file.write_text(json.dumps(result, indent=2, ensure_ascii=False,
                                       default=str))
    failing = result.get("failing") or []
    print(f"CHECKER task={task_id} ran={result.get('ran')} "
          f"reward={result.get('reward')} "
          f"grader_reward={result.get('grader_reward')}")
    if result.get("judge_model"):
        print(f"CHECKER judge_model={result['judge_model']}")
    if result.get("paper") is not None:
        print("CHECKER paper re-score applied "
              f"(official-equivalent reward={result['reward']})")
    for line in log:
        print(f"CHECKER note: {line}")
    if result.get("ran"):
        if failing:
            print(f"CHECKER FAILING ({len(failing)}):")
            for item in failing[:40]:
                print(f"  - {item}")
            if len(failing) > 40:
                print(f"  ... and {len(failing) - 40} more (see "
                      f"{checker_file})")
        else:
            print("CHECKER FAILING (0): none — checker clean")
    else:
        print(f"CHECKER ERROR: {result.get('why')}")
        if result.get("tail"):
            print(result["tail"][-1500:])
    print("CHECKER_JSON " + json.dumps(
        {"task": task_id, "ran": result.get("ran"),
         "reward": result.get("reward"),
         "grader_reward": result.get("grader_reward"),
         "failing": failing, "method": result.get("method"),
         "judge_model": result.get("judge_model")}, ensure_ascii=False))
    return 0 if result.get("ran") else 2


if __name__ == "__main__":
    raise SystemExit(main())
