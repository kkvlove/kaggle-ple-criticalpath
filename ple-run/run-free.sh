#!/usr/bin/env bash
# Inside Codespace. Needs GEMINI_API_KEY secret (free AI Studio, no billing).
# Optional TASKS=task1,task2 to run subset (quota!). Default all 29.
set -euo pipefail
cd "$(dirname "$0")"
: "${GEMINI_API_KEY:?set GEMINI_API_KEY secret first}"
# Disk fix 2026-12-23: run 51288222880 died No space left (harbor docker
# images accumulate across sequential tasks). Free runner bloat + prune
# docker at start (clears previous task) and end of each task.
sudo rm -rf /usr/share/dotnet /usr/local/lib/android /opt/ghc /usr/local/share/boost /opt/hostedtoolcache/CodeQL /usr/share/swift /usr/local/share/powershell /usr/share/miniconda /opt/microsoft 2>/dev/null || true
sudo apt-get clean 2>/dev/null || true
docker system prune -af --volumes >/dev/null 2>&1 || true
df -h / || true
command -v docker >/dev/null && docker info >/dev/null
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv tool install harbor==0.20.0 --with websockets || true
[ -d ple ] || git clone --depth 1 https://github.com/google-research/ple.git ple
[ -d entry ] || { mkdir -p entry && tar xzf entry.tar.gz -C entry; }
# Deliverable-first fix 2026-12-23: run 51298049306 three docx memo tasks
# scored 0, no file written (old parse_deliverable only knew .zip, so no
# skeleton/forced write). entry.tar.gz sha is pinned in the workflow, so
# overlay the fixed serve.py (same as harness/serve.py) at runtime.
[ -f serve_fixed.py ] && cp -f serve_fixed.py entry/serve.py
export HARNESS_MAX_CALLS="${HARNESS_MAX_CALLS:-18}" PROXY_MAX_CALLS="${PROXY_MAX_CALLS:-18}" JUDGE_MAX_CALLS="${JUDGE_MAX_CALLS:-4}"
export MODEL_PROXY_KEY="$(openssl rand -hex 24)" MODEL_PROXY_URL=http://localhost:4000
python3 free_proxy.py > proxy.log 2>&1 &
for i in $(seq 1 30); do curl -sf http://localhost:4000/health >/dev/null && break || sleep 2; done
cd ple
uv run python -m kit validate ../entry
if [ -n "${TASKS:-}" ]; then uv run python eval/run.py ../entry --tasks "$TASKS" ${TASKS_DIR:+--tasks-dir "$TASKS_DIR"};
else uv run python eval/run.py ../entry ${TASKS_DIR:+--tasks-dir "$TASKS_DIR"}; fi
uv run python -m kit artifacts ../entry
uv run python -m kit check ../entry
docker system prune -af --volumes >/dev/null 2>&1 || true
df -h / || true
echo "DONE tar: tar czf ../artifacts.tar.gz -C ../entry artifacts"
