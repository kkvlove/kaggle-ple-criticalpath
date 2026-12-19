#!/usr/bin/env python3
"""OpenAI-compatible proxy: google-cloud names -> same models on AI Studio free tier.
Env: GEMINI_API_KEY (free AI Studio key), MODEL_PROXY_KEY (client key), PORT=4000.
Judge names map to gemini-3.5-flash-lite (local judge only, per eval/README any endpoint)."""
import os, json, urllib.request, urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
MAP = {
 "gemini-3.8-flash": "gemini-3.8-flash",
 "gemini-4-hydrogen": "gemini-4-hydrogen",
 "gemma-4-26b": "gemma-4-26b-a4b-it",
 "claude-opus-5-5": "gemini-3.5-flash-lite",
 "claude-opus-5-5-judge": "gemini-3.5-flash-lite",
 "claude-opus-5": "gemini-3.5-flash-lite",
}
CALLS = {"n": 0}
MAX_CALLS = int(os.environ.get("PROXY_MAX_CALLS", "18"))  # hard quota guard
UP = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        body = json.dumps({"data":[{"id":k,"object":"model"} for k in MAP]}).encode() if self.path.rstrip('/').endswith('/models') else b'{"status":"ok"}'
        self.send_response(200); self.send_header('Content-Type','application/json'); self.end_headers(); self.wfile.write(body)
    def do_POST(self):
        if self.headers.get('Authorization','') != 'Bearer ' + os.environ.get('MODEL_PROXY_KEY',''):
            self.send_response(401); self.end_headers(); return
        CALLS["n"] += 1
        print(f"upstream call {CALLS['n']}/{MAX_CALLS}", flush=True)
        if CALLS["n"] > MAX_CALLS:
            body = json.dumps({"error": {"message": "proxy call budget exhausted", "code": 429}}).encode()
            self.send_response(429); self.send_header('Content-Type','application/json')
            self.send_header('Content-Length',str(len(body))); self.end_headers(); self.wfile.write(body); return
        payload = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        payload['model'] = MAP.get(payload.get('model',''), payload.get('model',''))
        if payload['model'].startswith('gemma'): payload.pop('reasoning_effort', None)
        req = urllib.request.Request(UP, data=json.dumps(payload).encode(),
            headers={'Authorization':'Bearer '+os.environ['GEMINI_API_KEY'],'Content-Type':'application/json'})
        try:
            with urllib.request.urlopen(req, timeout=1800) as r:
                data = r.read(); code = r.status
        except urllib.error.HTTPError as e:
            data = e.read(); code = e.code
        self.send_response(code); self.send_header('Content-Type','application/json')
        self.send_header('Content-Length',str(len(data))); self.end_headers(); self.wfile.write(data)
ThreadingHTTPServer(('0.0.0.0', int(os.environ.get('PORT','4000'))), H).serve_forever()
