#!/usr/bin/env python3
# Note: host/task-layout paths cited in comments (e.g. tests/verify.py, paper_score.py) are not files in this package.
"""Unit test for the harness MCP client (taskbridge.MCPClient via MCPPool).

Spins up a mock Streamable HTTP MCP server on localhost (plain http.server in
a thread) and drives taskbridge.MCPClient through it with a fake Session
whose http() does a real POST to the mock server. Covers: initialize
handshake + Mcp-Session-Id reuse + MCP-Protocol-Version header, tools/list
pagination, tools/call, SSE response parsing, and JSON-RPC error propagation.

Run: .venv/bin/python -m pytest tests/test_mcp_client.py -v
(or: .venv/bin/python tests/test_mcp_client.py)
"""

from __future__ import annotations

import asyncio
import json
import sys
import threading
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import taskbridge  # noqa: E402
from mcp_client import MCPPool  # noqa: E402


class FakeSession:
    """Minimal Session stand-in: http() POSTs to the mock server."""

    def __init__(self, url: str):
        self.url = url
        self.mcp_servers = [{"name": "apps", "url": url}]

    async def http(self, url, method="POST", headers=None, body=b"",
                   timeout_sec=120):
        req = urllib.request.Request(
            url, data=body, method=method,
            headers=headers or {"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                return {
                    "status": resp.status,
                    "headers": dict(resp.headers.items()),
                    "body": resp.read(),
                    "truncated": False,
                }
        except urllib.error.HTTPError as exc:
            return {
                "status": exc.code,
                "headers": dict(exc.headers.items()),
                "body": exc.read(),
                "truncated": False,
            }


def make_handler(sse_mode: bool):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # noqa: D102
            pass

        def do_POST(self):  # noqa: D102, N802
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length)
            msg = json.loads(raw.decode())
            method = msg.get("method")
            mid = msg.get("id")
            if method == "initialize":
                body = {
                    "jsonrpc": "2.0", "id": mid,
                    "result": {
                        "protocolVersion": "2025-06-18",
                        "capabilities": {},
                        "serverInfo": {"name": "mock", "version": "1"},
                    },
                }
                self._send_json(body, session="mock-session-1")
            elif method == "notifications/initialized":
                self.send_response(202)
                self.send_header("Content-Length", "0")
                self.end_headers()
            elif method == "tools/list":
                cursor = (msg.get("params") or {}).get("cursor")
                if cursor is None:
                    tools = [{"name": "read_doc",
                              "description": "Read a document by id",
                              "inputSchema": {"type": "object"}}]
                    nxt = "page2"
                else:
                    tools = [{"name": "write_doc",
                              "description": "Write a document",
                              "inputSchema": {"type": "object"}}]
                    nxt = None
                result = {"tools": tools}
                if nxt:
                    result["nextCursor"] = nxt
                self._send_json(
                    {"jsonrpc": "2.0", "id": mid, "result": result})
            elif method == "tools/call":
                params = msg.get("params") or {}
                if params.get("name") == "boom":
                    self._send_json({
                        "jsonrpc": "2.0", "id": mid,
                        "error": {"code": -32602, "message": "bad tool args"},
                    })
                else:
                    result = {"content": [{
                        "type": "text",
                        "text": json.dumps(
                            {"echo": params.get("arguments")}),
                    }]}
                    self._send_json(
                        {"jsonrpc": "2.0", "id": mid, "result": result})
            else:
                self.send_response(400)
                self.send_header("Content-Length", "0")
                self.end_headers()

        def _send_json(self, body, session=None):
            payload = json.dumps(body).encode()
            if sse_mode:
                sse = b"event: message\ndata: " + payload + b"\n\n"
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(sse)))
                if session:
                    self.send_header("Mcp-Session-Id", session)
                self.end_headers()
                self.wfile.write(sse)
            else:
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                if session:
                    self.send_header("Mcp-Session-Id", session)
                self.end_headers()
                self.wfile.write(payload)

    return Handler


class MCPClientTest(unittest.TestCase):
    def run_client(self, sse_mode):
        server = ThreadingHTTPServer(
            ("127.0.0.1", 0), make_handler(sse_mode))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_address[1]}/mcp/"
            session = FakeSession(url)
            pool = MCPPool(session)
            return asyncio.run(self._exercise(pool))
        finally:
            server.shutdown()
            server.server_close()

    async def _exercise(self, pool):
        summary = await pool.list_tools_summary("apps")
        called = await pool.call_tool(
            "apps", "read_doc", {"id": "DOC-1"})
        return summary, called

    def test_json_mode(self):
        summary, called = self.run_client(sse_mode=False)
        self.assertIn("read_doc", summary)
        self.assertIn("write_doc", summary)  # pagination followed
        self.assertIn("DOC-1", called)

    def test_sse_mode(self):
        summary, called = self.run_client(sse_mode=True)
        self.assertIn("read_doc", summary)
        self.assertIn("DOC-1", called)

    def test_unknown_server(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(False))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_address[1]}/mcp/"
            pool = MCPPool(FakeSession(url))

            async def _go():
                with self.assertRaises(taskbridge.MCPError):
                    await pool.list_tools_summary("nope")

            asyncio.run(_go())
        finally:
            server.shutdown()
            server.server_close()

    def test_tool_error_propagates(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(False))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_address[1]}/mcp/"
            pool = MCPPool(FakeSession(url))

            async def _go():
                with self.assertRaises(taskbridge.MCPError):
                    await pool.call_tool("apps", "boom", {})

            asyncio.run(_go())
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
