#!/usr/bin/env python3
"""OpenAI-compatible proxy: google-cloud names -> same models on AI Studio free tier.
Env: GEMINI_API_KEY (free AI Studio key), MODEL_PROXY_KEY (client key), PORT=4000.
Judge names map to gemini-3.5-flash-lite (local judge only, per eval/README any endpoint).

Hard budget: at most PROXY_MAX_CALLS harness calls are FORWARDED upstream;
attempts past the cap are rejected locally with 429 and never forwarded
(logged as "blocked call", not "upstream call"). Judge calls have their own
small cap (JUDGE_MAX_CALLS) so grading cannot eat the harness budget.
GET /health advertises {"max_calls": N} so the harness inside the task
container (which never receives HARNESS_MAX_CALLS) can cap itself."""
import os, json, threading, urllib.request, urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
MAP = {
 "gemini-3.8-flash": "gemini-3.8-flash",
 "gemini-4-hydrogen": "gemini-4-hydrogen",
 "gemma-4-26b": "gemma-4-26b-a4b-it",
 "claude-opus-5-5": "gemini-3.5-flash-lite",
 "claude-opus-5-5-judge": "gemini-3.5-flash-lite",
 "claude-opus-5": "gemini-3.5-flash-lite",
}
JUDGE_MODELS = {"claude-opus-5-5", "claude-opus-5-5-judge", "claude-opus-5"}
CALLS = {"harness": 0, "judge": 0, "blocked": 0}
LOCK = threading.Lock()
MAX_CALLS = int(os.environ.get("PROXY_MAX_CALLS", "18"))  # hard quota guard
JUDGE_MAX_CALLS = int(os.environ.get("JUDGE_MAX_CALLS", "4"))
UP = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _send(self, code, body):
        self.send_response(code); self.send_header('Content-Type','application/json')
        self.send_header('Content-Length',str(len(body))); self.end_headers(); self.wfile.write(body)
    def do_GET(self):
        if self.path.rstrip('/').endswith('/models'):
            body = json.dumps({"data":[{"id":k,"object":"model"} for k in MAP]}).encode()
        else:
            with LOCK:
                body = json.dumps({"status":"ok","max_calls":MAX_CALLS,
                    "used_calls":CALLS["harness"],"judge_max_calls":JUDGE_MAX_CALLS}).encode()
        self._send(200, body)
    def do_POST(self):
        if self.headers.get('Authorization','') != 'Bearer ' + os.environ.get('MODEL_PROXY_KEY',''):
            self.send_response(401); self.end_headers(); return
        payload = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        model = payload.get('model','')
        kind = "judge" if model in JUDGE_MODELS else "harness"
        cap = JUDGE_MAX_CALLS if kind == "judge" else MAX_CALLS
        with LOCK:
            if CALLS[kind] >= cap:
                CALLS["blocked"] += 1
                print(f"blocked call kind={kind} cap={cap} (not forwarded)", flush=True)
                body = json.dumps({"error": {"message": "proxy call budget exhausted", "code": 429}}).encode()
                self._send(429, body); return
            CALLS[kind] += 1
            n = CALLS[kind]
        print(f"upstream call {n}/{cap}" if kind == "harness" else f"judge call {n}/{cap}", flush=True)
        payload['model'] = MAP.get(model, model)
        if payload['model'].startswith('gemma'): payload.pop('reasoning_effort', None)
        req = urllib.request.Request(UP, data=json.dumps(payload).encode(),
            headers={'Authorization':'Bearer '+os.environ['GEMINI_API_KEY'],'Content-Type':'application/json'})
        try:
            with urllib.request.urlopen(req, timeout=1800) as r:
                data = r.read(); code = r.status
        except urllib.error.HTTPError as e:
            data = e.read(); code = e.code
        self._send(code, data)
if __name__ == "__main__":
    ThreadingHTTPServer(('0.0.0.0', int(os.environ.get('PORT','4000'))), H).serve_forever()
