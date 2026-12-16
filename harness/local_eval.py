#!/usr/bin/env python3
# Note: host/task-layout paths cited in comments (e.g. tests/verify.py, paper_score.py) are not files in this package.
"""Local smoke evaluator for harness v2 (no Docker needed).

A minimal fake evaluator speaking the serve protocol (kit docs/protocol.md):
it launches harness/serve.py, sends one task, and answers its exec/read_file/
write_file/http requests against a local copy of the task's filesystem. Use it
to smoke-test the harness agent loop + model calls on tasks without MCP
servers. MCP servers do not exist locally: http requests fail the way they
would when a task has no MCP server, and the MCP client is unit-tested
separately (tests/test_mcp_client.py) against a mock Streamable HTTP server.

The task's dataset files are never modified: the filesystem is copied to
runs/<task>/workdir first. The v3 checker runs host-side only: the worker or
verifier calls the `run_checker` tool, local_eval.py runs run_checker.py as
root and returns only reward + failing items -- the checker code, the
dataset paths and the grade file never enter the agent's view. The agent
shell itself runs as the unprivileged `agent` user and owns only its
workdir; after `done`, try_grade() runs the same checker to produce the
local grade (checks-judge tasks are graded with the free Gemini endpoint
as the approximate local judge -- the official judge is Claude Opus 5.5).
A post-run audit greps the transcript for grading-side markers; a hit
voids the grade in summary.json (the raw grade.json is kept for forensics).

Usage:
  .venv/bin/python local_eval.py --task frame-extension-method [--timeout 3600]
  [--model gemini-3.5-flash-lite] [--out runs] [--grade-timeout 900]

After `done`, it checks the task card's deliverables exist and, for checks
tasks, tries the task's own tests/verify.py locally. A verify.py run can fail
for environment reasons (it expects the verifier container); that is recorded,
not treated as a harness failure.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import websockets

HERE = Path(__file__).resolve().parent
PLE = HERE.parent
DATA = PLE / "data"
KEY_FILE = Path(os.environ.get("PLE_API_KEY_FILE",
                               Path.home() / ".config" / "ple" / "api_key"))

MAX_OUTPUT_BYTES = 100_000
MAX_READ_BYTES = 10_000_000


def clip_output(text: str) -> tuple[str, bool]:
    """Head/tail truncation like the evaluator (100 KB cap)."""
    raw = text.encode("utf-8", "replace")
    if len(raw) <= MAX_OUTPUT_BYTES:
        return text, False
    half = MAX_OUTPUT_BYTES // 2
    head = raw[:half].decode("utf-8", "replace")
    tail = raw[-half:].decode("utf-8", "replace")
    return (
        f"{head}\n[... {len(raw) - MAX_OUTPUT_BYTES} bytes cut ...]\n{tail}",
        True,
    )


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def load_card(task_id: str) -> dict:
    for line in open(DATA / "task_cards.jsonl"):
        row = json.loads(line)
        if row.get("task_id") == task_id:
            return row
    raise SystemExit(f"task {task_id!r} not in task_cards.jsonl")


def container_workdir(task_dir: Path) -> str:
    """The agent's working directory in the task container.

    Parsed from the task Dockerfile's WORKDIR (e.g. ``/filesystem`` for the
    field_eng tasks, ``/app/files/frontier__DCBim__p6_002`` for
    data-center-site-model, whose image symlinks /filesystem -> /app/files
    and sets WORKDIR to the task root). Default ``/filesystem``.
    """
    dockerfile = task_dir / "environment" / "Dockerfile"
    try:
        for line in dockerfile.read_text().splitlines():
            m = re.match(r"\s*WORKDIR\s+(\S+)", line)
            if m:
                return m.group(1)
    except OSError:
        pass
    return "/filesystem"


def strip_container_root(path: str) -> str:
    """Map a container path to a path relative to the local workdir copy.

    Both ``/filesystem/...`` and ``/app/files/...`` (the data-center image
    symlinks /filesystem -> /app/files) refer to the same tree, which is
    what the local workdir holds.
    """
    for prefix in ("/filesystem/", "/app/files/"):
        if path.startswith(prefix):
            return path[len(prefix):]
    if path in ("/filesystem", "/app/files"):
        return ""
    return path.lstrip("/")


class LocalEvaluator:
    def __init__(self, task_id: str, timeout_sec: int, out_dir: Path):
        self.task_id = task_id
        self.timeout_sec = timeout_sec
        self.out_dir = out_dir
        self.card = load_card(task_id)
        self.task_dir = DATA / "tasks" / task_id
        self.workdir = out_dir / "workdir"
        # The agent's cwd inside the container (task-root for tasks whose
        # image sets WORKDIR there); exec commands run here.
        self.container_cwd = container_workdir(self.task_dir)
        self.agent_root = (self.workdir
                           / strip_container_root(self.container_cwd))
        self.transcript: list[dict] = []
        self.usage = {"input": 0, "output": 0, "calls": 0}
        self.logs: list[str] = []
        self.pending: dict[str, asyncio.Future] = {}
        self.done: asyncio.Future | None = None
        self.ws = None
        self.started = time.time()

    def record(self, msg: dict) -> None:
        self.transcript.append({"t": round(time.time() - self.started, 1), **msg})

    async def handle_request(self, msg: dict) -> None:
        kind, rid = msg.get("type"), msg.get("id")
        try:
            if kind == "exec":
                result = await self.do_exec(msg)
            elif kind == "read_file":
                result = await self.do_read(msg)
            elif kind == "write_file":
                result = await self.do_write(msg)
            elif kind == "check":
                result = await asyncio.to_thread(self.do_check)
            elif kind == "http":
                result = {
                    "ok": False,
                    "error": "local mode: no MCP servers are running",
                }
            else:
                result = {"ok": False, "error": f"unknown request type {kind!r}"}
        except Exception as exc:  # noqa: BLE001 - report as evaluator error
            result = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        await self.ws.send(json.dumps({"type": "result", "id": rid, **result}))

    def resolve(self, path: str) -> Path:
        """Resolve a container path against the local workdir copy."""
        target = (self.workdir / strip_container_root(path)).resolve()
        if not str(target).startswith(str(self.workdir.resolve())):
            raise ValueError(f"path escapes workdir: {path}")
        return target

    async def do_exec(self, msg: dict) -> dict:
        command = msg.get("command") or ""
        timeout = min(int(msg.get("timeout_sec") or 120), 600)
        try:
            # Isolation (v3): the agent shell runs as the unprivileged
            # `agent` user, never as root. It can only read/write its own
            # workdir (chown agent:agent); the dataset, the harness code,
            # /grader and the key file are root-only and unreachable.
            proc = await asyncio.create_subprocess_exec(
                "/usr/sbin/runuser", "-u", "agent", "--",
                "bash", "-c", command,
                cwd=str(self.agent_root),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                env={
                    "HOME": str(self.agent_root),
                    "PATH": "/usr/bin:/bin",
                    "TMPDIR": "/tmp",
                    "USER": "agent",
                    "LOGNAME": "agent",
                },
            )
            try:
                out, _ = await asyncio.wait_for(proc.communicate(), timeout)
                timed_out = False
            except asyncio.TimeoutError:
                proc.kill()
                out, _ = await proc.communicate()
                timed_out = True
            text = out.decode("utf-8", "replace")
            clipped, truncated = clip_output(text)
            return {
                "exit_code": 124 if timed_out else (proc.returncode or 0),
                "output": clipped,
                "truncated": truncated,
                "timed_out": timed_out,
            }
        except FileNotFoundError as exc:
            return {"exit_code": 127, "output": str(exc), "truncated": False,
                    "timed_out": False}

    def do_check(self) -> dict:
        """Run the task checker host-side (root) and return only a summary.

        The agent never sees the checker code, the dataset paths, or the
        grade file: only reward + failing items come back over the wire.
        Runs in a thread because try_grade() blocks on subprocesses.
        """
        grade = try_grade(self.task_id, self.workdir, self.out_dir,
                          timeout=900)
        if not grade.get("ran"):
            return {"ok": True, "ran": False,
                    "why": grade.get("why", "checker did not run"),
                    "reward": None, "grader_reward": None, "failing": []}
        return {"ok": True, "ran": True,
                "reward": grade.get("reward"),
                "grader_reward": grade.get("grader_reward"),
                "failing": grade.get("failing") or [],
                "judge_model": grade.get("judge_model")}

    async def do_read(self, msg: dict) -> dict:
        target = self.resolve(msg.get("path") or "")
        if not target.is_file():
            return {"ok": False, "error": f"no such file: {msg.get('path')}"}
        data = target.read_bytes()
        if len(data) > MAX_READ_BYTES:
            return {
                "ok": False,
                "error": f"{msg.get('path')} is {len(data)} bytes, over the"
                " 10 MB a read returns",
            }
        return {
            "ok": True,
            "content_b64": base64.b64encode(data).decode(),
            "size": len(data),
            "truncated": False,
        }

    async def do_write(self, msg: dict) -> dict:
        target = self.resolve(msg.get("path") or "")
        data = base64.b64decode(msg.get("content_b64") or "")
        if len(data) > MAX_READ_BYTES:
            return {"ok": False, "error": "write over the 10 MB a call carries"}
        target.parent.mkdir(parents=True, exist_ok=True)
        mode = "ab" if msg.get("append") else "wb"
        with open(target, mode) as handle:
            handle.write(data)
        return {"ok": True, "size": target.stat().st_size}

    async def pump(self) -> None:
        """Read server frames; dispatch results and one-way messages."""
        try:
            async for raw in self.ws:
                msg = json.loads(raw)
                self.record(msg)
                mtype = msg.get("type")
                if mtype == "result" and msg.get("id") in self.pending:
                    fut = self.pending.pop(msg["id"])
                    if not fut.done():
                        fut.set_result(msg)
                elif mtype == "log":
                    self.logs.append(str(msg.get("text") or ""))
                elif mtype == "usage":
                    self.usage["input"] += int(msg.get("input_tokens") or 0)
                    self.usage["output"] += int(msg.get("output_tokens") or 0)
                    self.usage["calls"] += 1
                elif mtype == "done":
                    if self.done and not self.done.done():
                        self.done.set_result(msg)
                elif mtype == "error":
                    if self.done and not self.done.done():
                        self.done.set_exception(RuntimeError(msg.get("message")))
                elif mtype in ("exec", "read_file", "write_file", "http",
                               "check"):
                    asyncio.create_task(self.handle_request(msg))
                else:
                    self.logs.append(f"ignored frame type: {mtype}")
        except websockets.ConnectionClosed:
            if self.done and not self.done.done():
                self.done.set_exception(RuntimeError("websocket closed"))

    async def run(self, model: str, base_url: str, api_key: str) -> dict:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        _secure_out_dir(self.out_dir, self.workdir)
        src_fs = self.task_dir / "environment" / "filesystem"
        if self.workdir.exists():
            shutil.rmtree(self.workdir)
        shutil.copytree(src_fs, self.workdir)
        # Isolation (v3): the agent owns only its workdir. No checker is
        # injected any more -- the worker/verifier call the `run_checker`
        # tool instead, which runs host-side (see do_check) and returns
        # only reward + failing items. The checker code and the dataset
        # paths never enter the agent's view.
        self.agent_root.mkdir(parents=True, exist_ok=True)
        subprocess.run(["chown", "-R", "agent:agent", str(self.workdir)],
                       check=True)
        subprocess.run(["chmod", "-R", "u+rwX", str(self.workdir)],
                       check=True)
        instruction = (self.task_dir / "instruction.md").read_text()
        port = free_port()
        env = dict(os.environ)
        env.update({
            "PORT": str(port),
            "MODEL_NAME": model,
            "OPENAI_BASE_URL": base_url,
            "OPENAI_API_KEY": api_key,
            "MAX_OUTPUT_TOKENS": "32000",
            "REASONING_EFFORT": "high",
        })
        serve_log = open(self.out_dir / "serve.log", "w")
        proc = subprocess.Popen(
            [str(HERE / ".venv" / "bin" / "python"), str(HERE / "serve.py")],
            cwd=str(HERE), env=env,
            stdout=serve_log, stderr=subprocess.STDOUT,
        )
        try:
            # Probe with a real WebSocket handshake (a bare TCP connect
            # makes the server log a failed-handshake traceback).
            self.ws = None
            connect_deadline = time.time() + 120
            while time.time() < connect_deadline:
                if proc.poll() is not None:
                    raise RuntimeError(
                        f"serve.py exited early (rc={proc.returncode});"
                        " see serve.log"
                    )
                try:
                    self.ws = await websockets.connect(
                        f"ws://127.0.0.1:{port}",
                        max_size=16 * 2**20, ping_interval=None,
                    )
                    break
                except OSError:
                    await asyncio.sleep(0.5)
            if self.ws is None:
                raise RuntimeError(
                    "serve.py did not accept a websocket connection")
            self.done = asyncio.get_running_loop().create_future()
            pump_task = asyncio.create_task(self.pump())
            await self.ws.send(json.dumps({
                "type": "task",
                "protocol": 1,
                "session": f"local-{self.task_id}",
                "instruction": instruction,
                "workdir": self.container_cwd,
                "limits": {
                    "agent_timeout_sec": self.timeout_sec,
                    "exec_timeout_sec": 600,
                    "max_output_bytes": MAX_OUTPUT_BYTES,
                    "max_write_bytes": MAX_READ_BYTES,
                },
                "mcp_servers": self.card.get("mcp_servers") or [],
            }))
            try:
                done_msg = await asyncio.wait_for(
                    self.done, timeout=self.timeout_sec + 60
                )
                outcome = "done"
                final_message = done_msg.get("final_message") or ""
            except asyncio.TimeoutError:
                outcome = "timeout"
                final_message = ""
                try:
                    await self.ws.send(json.dumps(
                        {"type": "cancel", "reason": "timeout"}))
                    done_msg = await asyncio.wait_for(self.done, timeout=15)
                    outcome = "done-after-cancel"
                    final_message = done_msg.get("final_message") or ""
                except (asyncio.TimeoutError, RuntimeError):
                    pass
            pump_task.cancel()
            return {
                "task": self.task_id,
                "outcome": outcome,
                "final_message": final_message,
                "usage": self.usage,
                "wall_sec": round(time.time() - self.started, 1),
            }
        finally:
            if self.ws is not None:
                await self.ws.close()
            if proc.poll() is None:
                proc.send_signal(signal.SIGTERM)
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
            serve_log.close()
            (self.out_dir / "transcript.jsonl").write_text(
                "\n".join(json.dumps(m, ensure_ascii=False)
                          for m in self.transcript)
            )
            (self.out_dir / "logs.txt").write_text("\n".join(self.logs))


def _secure_out_dir(out_dir: Path, workdir: Path) -> None:
    """Lock down runs/<task>/ so the agent cannot read grades or other runs.

    The task dir itself is traverse-only (0711): the agent can reach its
    own workdir by absolute path but cannot list the directory. Every other
    file is 0600 root, every other directory 0700 root. The workdir is
    excluded -- it is agent-owned (see run()).
    """
    os.chmod(out_dir, 0o711)
    for item in out_dir.iterdir():
        if item.resolve() == workdir.resolve():
            continue
        if item.is_dir():
            for root, dirs, files in os.walk(item):
                for d in dirs:
                    os.chmod(Path(root) / d, 0o700)
                for f in files:
                    os.chmod(Path(root) / f, 0o600)
            os.chmod(item, 0o700)
        else:
            os.chmod(item, 0o600)


# Post-run integrity audit (v3): any of these strings in the transcript
# means the agent touched grading-side material (or was handed its path).
# No task instruction.md contains any of them (verified 2026-12-08), so a
# hit is a real signal, not a false positive from the task text.
AUDIT_MARKERS = (
    "tests/grading", "tests/evaluator", "truth.json", "optimum.json",
    "import grade", "import fdn_check", "grade.grade(", "geobench.verify",
    "register_map.json", "scoring.py", "/grader", "checker_config.json",
    "tests/verify.py", "paper_score.py", "grader_wheels", "test.sh",
    str(DATA),
    "/usr/local/lib/ple-grader-venv", "/tmp/paper_score_",
)


def audit_transcript(path: Path) -> dict:
    """Grep the run transcript for grading-side access; hits void the grade."""
    audited_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    try:
        text = path.read_text(errors="replace")
    except OSError:
        return {"clean": False, "hits": ["transcript unreadable"],
                "audited_at": audited_at}
    hits = sorted({m for m in AUDIT_MARKERS if m in text})
    return {"clean": not hits, "hits": hits, "audited_at": audited_at}


def check_deliverables(card: dict, workdir: Path) -> list[dict]:
    """Map the task card's container deliverable paths to the local workdir."""
    out = []
    for path in card.get("deliverables") or []:
        rel = strip_container_root(path)
        target = workdir / rel
        out.append({
            "path": path,
            "exists": target.exists(),
            "size": target.stat().st_size if target.exists() else 0,
            "is_dir": target.is_dir() if target.exists() else False,
        })
    return out


def try_grade(task_id: str, workdir: Path, out_dir: Path,
              timeout: int) -> dict:
    """Grade via harness/run_checker.py (v2) -- the same code path the agent
    runs in-session. Returns the grade dict when the checker runs, else the
    failure reason. For checks-judge tasks the local judge defaults to the
    free Gemini endpoint (approximate; the official judge is claude-opus-5-5)
    unless JUDGE_* env vars are already set.
    """
    task_dir = DATA / "tasks" / task_id
    if not (task_dir / "tests").is_dir():
        return {"ran": False, "why": "no tests/ dir for this task"}
    card = load_card(task_id)
    subs = [d for d in check_deliverables(card, workdir) if d["exists"]]
    if not subs:
        return {"ran": False, "why": "no deliverable produced"}
    env = dict(os.environ)
    if not env.get("JUDGE_BASE_URL"):
        try:
            key = KEY_FILE.read_text().strip()
        except OSError:
            key = ""
        if key:
            env["JUDGE_BASE_URL"] = ("https://generativelanguage.googleapis.com"
                                     "/v1beta/openai")
            env["JUDGE_API_KEY"] = key
            env["JUDGE_MODEL"] = "gemini-3.5-flash-lite"
    grade_out = out_dir / "grade.json"
    checker = HERE / "run_checker.py"
    try:
        proc = subprocess.run(
            [sys.executable, str(checker), "--task", task_id,
             "--workdir", str(workdir), "--data", str(DATA),
             "--dc-venv", str(HERE / ".dc-grader-venv" / "bin" / "python"),
             "--out", str(grade_out), "--grade-timeout", str(timeout)],
            capture_output=True, text=True, timeout=timeout + 300, env=env)
    except subprocess.TimeoutExpired:
        return {"ran": False, "why": f"run_checker timed out after {timeout}s"}
    except Exception as exc:  # noqa: BLE001
        return {"ran": False, "why": f"{type(exc).__name__}: {exc}"}
    checker_file = grade_out.with_name(grade_out.stem + ".checker.json")
    detail = {}
    if checker_file.exists():
        try:
            detail = json.loads(checker_file.read_text())
        except ValueError:
            pass
    if grade_out.exists():
        grade = json.loads(grade_out.read_text())
        return {"ran": True, "reward": grade.get("reward"),
                "grader_reward": detail.get("grader_reward"),
                "grade": grade,
                "failing": detail.get("failing") or [],
                "method": detail.get("method"),
                "judge_model": detail.get("judge_model")}
    return {"ran": False,
            "why": f"run_checker rc={proc.returncode}",
            "tail": (proc.stderr + proc.stdout)[-2000:]}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True)
    parser.add_argument("--timeout", type=int, default=3600,
                        help="agent_timeout_sec for the smoke run")
    parser.add_argument("--model", default="gemini-3.5-flash-lite")
    parser.add_argument("--base-url",
                        default="https://generativelanguage.googleapis.com"
                        "/v1beta/openai")
    parser.add_argument("--out", default=None)
    parser.add_argument("--grade-timeout", type=int, default=900)
    args = parser.parse_args()

    api_key = KEY_FILE.read_text().strip()
    out_dir = Path(args.out) if args.out else HERE / "runs" / args.task
    evaluator = LocalEvaluator(args.task, args.timeout, out_dir)
    result = asyncio.run(evaluator.run(args.model, args.base_url, api_key))
    (out_dir / "final_message.txt").write_text(result["final_message"])
    result["deliverables"] = check_deliverables(
        evaluator.card, evaluator.workdir)
    if result["outcome"].startswith("done"):
        result["grade"] = try_grade(
            args.task, evaluator.workdir, out_dir, args.grade_timeout)
    else:
        result["grade"] = {"ran": False, "why": "task did not finish"}
    # v3 integrity audit: a hit voids the grade (the raw grade.json on
    # disk is kept for forensics, but the summary must not report it).
    result["integrity"] = audit_transcript(out_dir / "transcript.jsonl")
    if not result["integrity"]["clean"]:
        result["grade"] = {
            "ran": False,
            "why": "integrity audit failed",
            "audit_hits": result["integrity"]["hits"],
            "original": result["grade"],
        }
    _secure_out_dir(out_dir, evaluator.workdir)
    (out_dir / "summary.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False))
    print(json.dumps({
        "task": result["task"], "outcome": result["outcome"],
        "usage": result["usage"], "wall_sec": result["wall_sec"],
        "deliverables": result["deliverables"], "grade": result["grade"],
        "integrity": result["integrity"],
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
