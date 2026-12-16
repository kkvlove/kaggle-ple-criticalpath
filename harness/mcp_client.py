# Copyright 2026 Google LLC (taskbridge.MCPClient) / harness additions Apache-2.0
"""MCP wiring for the harness: lazy per-server clients over taskbridge.MCPClient.

The task's MCP world servers (documents, spreadsheets, email, CAD, ...) are
only reachable from inside the task container, through the evaluator's `http`
requests. This module wraps taskbridge.MCPClient (Streamable HTTP: initialize
-> tools/list -> tools/call, session id reuse) and presents two agent tools:

- mcp_list_tools(server): tool names + one-line descriptions, bounded output
  (a catalog can hold hundreds of tools, ~500 KB; never dump it raw).
- mcp_call(server, tool, arguments): one tool call, text parts joined, clipped.

Clients initialize lazily on first use for a server and are cached per task.
Any MCP/transport failure is returned as an error string so the agent can
carry on without that server instead of crashing the run.
"""

from __future__ import annotations

import json

import taskbridge

CATALOG_CHARS = 8000
CALL_CHARS = 20000


class MCPPool:
  """Lazy MCP clients for one task session, keyed by server name."""

  def __init__(self, session: taskbridge.Session):
    self.session = session
    self._clients: dict[str, taskbridge.MCPClient] = {}
    self._catalogs: dict[str, str] = {}

  def servers(self) -> list[str]:
    """Names of the task's MCP servers, in task order."""
    return [
        str(s.get("name"))
        for s in self.session.mcp_servers
        if isinstance(s, dict) and s.get("name")
    ]

  async def _client(self, name: str) -> taskbridge.MCPClient:
    if name in self._clients:
      return self._clients[name]
    server = next(
        (
            s
            for s in self.session.mcp_servers
            if isinstance(s, dict) and s.get("name") == name
        ),
        None,
    )
    if server is None:
      raise taskbridge.MCPError(f"no MCP server named {name!r}")
    url = str(server.get("url") or "")
    if not url:
      raise taskbridge.MCPError(f"MCP server {name!r} has no url")
    client = taskbridge.MCPClient(self.session, url)
    await client.initialize()
    self._clients[name] = client
    return client

  async def list_tools_summary(self, name: str) -> str:
    """One bounded summary of a server's tool catalog (cached per server)."""
    if name in self._catalogs:
      return self._catalogs[name]
    client = await self._client(name)
    tools = await client.list_tools()
    lines, total = [], 0
    for tool in tools:
      line = f"- {tool['name']}: {(tool.get('description') or '')[:120]}"
      if total + len(line) > CATALOG_CHARS:
        lines.append(
            f"... ({len(tools) - len(lines)} more tools; call any by exact name)"
        )
        break
      lines.append(line)
      total += len(line)
    out = f"MCP server {name}: {len(tools)} tools\n" + "\n".join(lines)
    self._catalogs[name] = out
    return out

  async def call_tool(self, name: str, tool: str, arguments: dict) -> str:
    """Call one MCP tool and return its text content, clipped."""
    if not isinstance(arguments, dict):
      raise taskbridge.MCPError("arguments must be a JSON object")
    client = await self._client(name)
    result = await client.call_tool(tool, arguments)
    parts = []
    for item in result.get("content", []) or []:
      if not isinstance(item, dict):
        parts.append(str(item))
      elif item.get("type") == "text":
        parts.append(str(item.get("text") or ""))
      else:
        parts.append(json.dumps(item, ensure_ascii=False))
    text = "\n".join(parts)
    if result.get("isError"):
      text = "MCP tool reported an error:\n" + text
    return text[:CALL_CHARS] if len(text) > CALL_CHARS else text
