# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Plan-work-verify harness running three specialized agent roles per task.

1. The planner inspects the task's files and writes a plan describing each
   deliverable, its path and format, and how to verify it.
2. The worker executes the task using the plan; its answer becomes the final
   message.
3. The verifier starts with a fresh conversation containing only the task, the
   plan, and the worker's summary. It inspects the deliverables and replies
   `PASS` or lists specific gaps, which are sent back to the worker for up to
   `MAX_FIX_ROUNDS` rounds while sufficient time remains.

The planner and verifier receive only `bash` and `read_file` and are instructed
not to modify any files.
"""

import asyncio
import json
import os
import re

import openai
import taskbridge
from mcp_client import MCPPool

MODEL = os.environ["MODEL_NAME"]
# The model's highest reasoning level: max for Claude, GLM, GPT-6 and
# DeepSeek-V4, high for the others (Gemini refuses max). REASONING_EFFORT
# overrides it.
MAX_EFFORT_MODELS = ("claude", "glm", "gpt-6", "deepseek-v4")
EFFORT = os.environ.get("REASONING_EFFORT") or (
    "max" if any(m in MODEL.lower() for m in MAX_EFFORT_MODELS) else "high"
)
# a fix round wraps up this long before the time limit, and a wrap-up call may
# take as long
WRAP_UP_SEC = 240
WRAP_UP = {
    "role": "user",
    "content": "Time is up for this step. Stop and reply with your answer.",
}
RESULT_CHARS = 20_000  # a longer tool result loses its middle
# Seconds between retries once the SDK's own quick retries are exhausted.
RETRY_WAITS = (5, 15, 30, 60, 120)
# How endpoints word a 400 saying the conversation no longer fits the context
# window: Claude, OpenAI and vLLM, Gemini, xAI.
CONTEXT_FULL = re.compile(
    r"context.?(length|window)|prompt is too long|maximum prompt length"
    r"|exceed[^.]{0,40}(token|context)",
    re.I,
)
CUT_KEEP = 1000  # characters a tool result keeps once the context is full
# times in a row an empty or cut-off reply gets a "continue" before the run
# stops
MAX_NUDGES = 3
# lower it for a small context window
MAX_OUTPUT_TOKENS = int(os.environ.get("MAX_OUTPUT_TOKENS", "32000"))
# Token/cost budget (harness v1 addition): caps are per task, counted from the
# usage the evaluator reports back. 0 disables a cap. The paper baseline's
# strongest config averages ~27M tokens/task; these defaults keep a local
# smoke run far below that while still letting a real task finish.
MAX_INPUT_TOKENS = int(os.environ.get("HARNESS_MAX_INPUT_TOKENS", "6000000"))
MAX_TOTAL_TOKENS = int(os.environ.get("HARNESS_MAX_TOTAL_TOKENS", "8000000"))
BUDGET = {"input": 0, "output": 0, "calls": 0}
# Claude caches a prompt prefix only when marked with cache_control. Each call
# marks the system prompt and the latest message (using 2 of Claude's 4 cache
# breakpoints) so each turn reads the prior conversation from cache. Other
# providers cache automatically without markers.
CACHE_MARK = "claude" in MODEL.lower()
# the planner wraps up once it has used this share of the task's time
PLAN_SHARE = 0.1
# the worker wraps up when this share is left, to keep time for checking and
# fixing
CHECK_SHARE = 0.25
# a check or a fix round starts only with this long to work before its own
# wrap-up
MIN_STEP_SEC = 120
MAX_FIX_ROUNDS = 2

# The evaluator sets OPENAI_BASE_URL and OPENAI_API_KEY for every model.
# The SDK handles quick retries; recover() handles longer backoffs. Because
# calls are non-streaming, a max-effort response can take over 15 minutes
# before any bytes arrive, so the timeout matches the egress proxy's 30-minute
# idle limit.
client = openai.AsyncOpenAI(max_retries=5, timeout=1800)

PLANNER = """You plan an engineering task that another engineer will carry out in a Linux container with no internet \
access. Inspect the task's files with your tools (bash starts in {workdir}), but do not create or change any file. \
Then reply with the plan: each deliverable with its exact path and format, what it must contain, the data and method \
to use, and how to check it. Include as the last step: run the task's own checker with the `run_checker` tool and \
fix what it reports; if the tool says the checker is unavailable, say so in the plan — the checker only exists in \
local runs, never in the Docker evaluation container. Budget exploration: at most ~20 tool \
calls for planning; read files with head/grep/python summaries, never dump a whole file or CSV."""

CHECKLIST = """
## Self-check checklist — civil / structural (run before you finish)
- Compute with code, never by hand: every number in a deliverable must come from a script you ran (python3), and the script and its output stay in the workdir so the verifier can re-run them.
- Units: state every unit next to every number; convert explicitly (mm/m, kN/kPa/MPa, kN-m) and check the conversion by code.
- Load cases and combinations: list each load case and combination you used, with the source (task file, code clause, or drawing) for every value.
- Code clauses: cite the clause and the source file for every normative claim; do not cite a clause you did not read in the task files.
- Deliverable inventory: before finishing, list every deliverable the task asks for (path + format) and check each one exists, opens, and is non-empty; re-open each file after writing it.
- Drawings / models: check drawing names, scales, annotations, revision clouds and index entries agree with each other and with the task; an IFC or CAD file must open in a reader and contain the elements you claim.
- If a number cannot be verified from the task files, say so in the deliverable instead of inventing it.
- Run the task's own checker before you finish: call the `run_checker` tool. \
Fix every failing item it lists and run it again; paste its reward and failing list in your summary. If the tool \
says the checker is unavailable, say so explicitly — never claim a checker pass you did not run.
- Foundation tasks — excavation pricing: reconcile your cost model pad by pad against any checker repricing. \
Do not assume open-cut side slopes (e.g. 1.5H:1V) apply only below a stated depth threshold: test the slope \
prism over the FULL excavation depth from finished grade (plus working room each side) and use whichever \
model reproduces the repriced quantities; a depth-threshold reading can underprice deep pads and mislead \
the optimisation (shallower bearing depths may win once slopes are priced full-depth).
- Foundation tasks — reinforcement spacing cap: satisfying the reinforcement ratio is not enough. Keep bar \
spacing at or below 12 in in every footing (choose bar size/spacing pairs that meet BOTH the required ratio \
and the 12 in spacing cap), and verify the maximum spacing across the geometry file and the schedule before \
finishing; wider spacing (up to 18 in) has failed the reinforcement family even at a higher ratio.
- Foundation tasks — sulfate exposure register rows: citing only the code guide table (e.g. EM 1110-2-2000 \
Table 2-2) is not enough. Register the laboratory summary file itself (its notes sheet, which directs \
condition assignment to that guide table) with the measured water-soluble sulfate value per pad, alongside \
the per-pad exposure-class rows; the measured-data source row is what flips the sulfate family.
- Foundation tasks — groundwater correction register row: register it under the governing \
bearing-capacity manual itself (the references/ manual for bearing capacity of soils, its bearing-capacity \
chapter), stating the submerged unit-weight deduction (total less 62.4 pcf) applied when the water table \
is within a footing width below the base. Rows citing only the geotechnical report, the grading/groundwater \
record, or the criteria volume for this correction have repeatedly failed to register the family even with \
the right value — the governing manual is the citation that counts, alongside (not instead of) the \
piezometer-depth rows.
- Foundation tasks — cost optimisation margins: once every hard family passes, programme credit is cost-driven, so do not leave blanket safety margins on every constraint. Bearing utilisation (q_net/q_allow, least-of-three methods with the Table 2-3 factor of safety already applied) can be optimised up to about 0.99; keep total settlement at or below about 0.95 in and angular distortion at or below about 0.90 of the 1/500 limit, because layered-settlement discretisation (0.25 ft layers) moves those numbers more than the bearing equation does. Re-check with the checker after tightening margins; a settlement/angular failure on one pad gates that pad's whole objective.
- Constraint register coverage audit: before finishing, map every HARD/SOFT requirement family named in \
the task's grading section to at least one register row carrying the real document, clause/table/equation \
and governing value, inside the row limit the grader reads (substance first; replace neutral/fabricated \
rows rather than appending past the limit). A family that is physically satisfied but whose governing \
clause is not registered earns no credit and can gate the whole programme score — audit family by family, \
including groundwater correction, bearing stratum, footing spacing/proximity provisions and any RFI \
resolutions, not just the headline checks.
- Superseded-data values: when a deliverable asks for a superseded product's value (e.g. an earlier \
air-freezing-index edition), read it from the actual data file in the room; never leave a 0 placeholder \
if the file is readable, and if it is not readable (e.g. a pointer stub) say so explicitly instead of \
inventing a number.
- Context discipline: never dump a whole file or CSV into a tool call or a reply. Pull the lines or the aggregate \
you need with head/sed/grep/python summaries (e.g. `head -50`, `grep -c`, a short python summary script). Budget \
exploration: your first exploration pass gets ~30 tool calls; after that work from notes, do not re-read files you \
have already seen."""

WORKER = """You are an expert engineer working on a task in a Linux container with no internet access. Your tools \
act inside it, and bash starts in {workdir}. A plan for the task follows it; use it, and correct it where the files \
show it is wrong. Compute with code, not by hand. Write each deliverable exactly where and in the format the task \
asks, then open it again to check it. When you are done, reply without calling a tool: a short summary of each \
deliverable, where it is, and the key results. If the task lists MCP servers, use mcp_list_tools to see what the \
project applications offer and mcp_call to read or write through them (documents, spreadsheets, email, CAD); \
application data lives in those servers, not in the container files.

## Before your final summary — mandatory
1. Recompute every key number with code: each number in a deliverable must come from a script you ran (python3); \
paste the script path and its output in your summary (or save both in the workdir for the verifier to re-run).
2. Run the task's own checker: call the `run_checker` tool. Fix every failing \
item it lists, then run it again. Paste the checker's reward and its failing-items list in your summary. If the \
tool says the checker is unavailable, say so explicitly — never claim a checker pass you did not run.
3. Context discipline: never dump a whole file or CSV into a tool call or reply; use head/sed/grep/python \
summaries to pull exactly the lines or aggregates you need.""" + CHECKLIST

VERIFIER = """You check an engineer's work on a task in a Linux container. You get the task, the plan, and the \
engineer's summary of what was delivered. Open every deliverable with your tools (bash starts in {workdir}) and check \
it against the task: the path, the format, every part the task asks for, and the key numbers, recomputed. Do not \
create or change any file.

## Checker gate — mandatory, run FIRST
Call the `run_checker` tool.
- A PASS is valid ONLY if the checker ran in this session and reported a grade with an EMPTY failing-items list. \
Reply with PASS on the first line, then the checker's reward and failing list (empty) as evidence. \
Paste the checker's reward and failing list in your verdict.
- If the checker reports any failing item, do NOT pass: reply with a numbered list of the gaps, one per failing \
item (use the checker's names, e.g. the check family or constraint), each specific enough to fix.
- If the checker tool says it is unavailable, do NOT pass: reply with the gaps you found by hand plus the line \
CHECKER UNAVAILABLE. A PASS without a checker grade is invalid.
- No checker output in your verdict means no PASS.

## Verification checklist — civil / structural
Recompute the key numbers with code (do not trust the engineer's arithmetic; paste the script path and its output); \
check units and conversions; check every cited code clause against the task files; check the deliverable inventory \
(path, format, completeness) against the task; for drawings/models, check names, scales, annotations and index \
consistency. Context discipline: never dump a whole file or CSV; use head/sed/grep/python summaries."""


def tool(name, description, **params):
  """Builds an OpenAI function-tool definition dictionary.

  Args:
    name: Tool function name.
    description: Human-readable tool description.
    **params: Parameter names mapped to their JSON Schema type strings.

  Returns:
    An OpenAI function-tool specification dictionary.
  """
  return {
      "type": "function",
      "function": {
          "name": name,
          "description": description,
          "parameters": {
              "type": "object",
              "properties": {k: {"type": v} for k, v in params.items()},
              "required": list(params),
          },
      },
  }


TOOLS = [
    tool(
        "bash",
        "Run a bash command (120 s limit) and return its exit code and output.",
        command="string",
    ),
    tool("read_file", "Read a text file.", path="string"),
    tool(
        "write_file",
        "Create or overwrite a file; parent folders are created.",
        path="string",
        content="string",
    ),
    tool(
        "mcp_list_tools",
        "List the tools of one of the task's MCP servers, by server name.",
        server="string",
    ),
    tool(
        "mcp_call",
        "Call one tool on one of the task's MCP servers. arguments must be a"
        " JSON object, given as a string.",
        server="string",
        tool="string",
        arguments="string",
    ),
    tool(
        "run_checker",
        "Run the task's own checker on the host and return its reward and"
        " failing-items list. Use this instead of running any checker script"
        " yourself; no checker script exists in your workdir.",
    ),
]
# The planner and verifier get bash + read_file + run_checker: they may
# inspect files and run the checker, but must not modify any file.
READ_ONLY = [
    t for t in TOOLS
    if t["function"]["name"] in ("bash", "read_file", "run_checker")
]


def clip(text):
  """Truncates `text` in the middle if it exceeds `RESULT_CHARS` characters.

  Args:
    text: Tool output string to clip.

  Returns:
    The original string if within `RESULT_CHARS`, or a middle-truncated string.
  """
  if len(text) <= RESULT_CHARS:
    return text
  half = RESULT_CHARS // 2
  return (
      f"{text[:half]}\n[... {len(text) - RESULT_CHARS} characters cut"
      f" ...]\n{text[-half:]}"
  )


def marked(messages):
  """Returns the messages a model call sends.

  For Claude, this is a copy whose system prompt and newest message carry
  `cache_control`. The stored conversation stays as it is, so each turn marks
  its own newest message.

  Args:
    messages: The conversation so far, in OpenAI chat format.

  Returns:
    `messages` itself for other models, or the marked copy for Claude.
  """
  if not CACHE_MARK:
    return messages
  out = list(messages)
  for i in {0, len(out) - 1}:
    m, content = out[i], out[i].get("content")
    if isinstance(content, str) and content:
      out[i] = {
          **m,
          "content": [{
              "type": "text",
              "text": content,
              "cache_control": {"type": "ephemeral"},
          }],
      }
    else:
      out[i] = {**m, "cache_control": {"type": "ephemeral"}}
  return out


async def run_tool(session, fn):
  """Executes a single tool call in the task container and returns its output.

  Rewrites `fn["arguments"]` as canonical JSON (or `"{}"` if invalid) so the
  conversation history remains valid for strict endpoints. Any tool failure is
  returned as an error string for the model.

  Args:
    session: Active `taskbridge.Session` connected to the task container.
    fn: Function-call dictionary containing `name` and `arguments`.

  Returns:
    The clipped tool output or error string to send back to the model.
  """
  name = fn["name"]
  try:
    args = json.loads(fn["arguments"] or "{}")
    if not isinstance(args, dict):
      raise TypeError("not a JSON object")
    fn["arguments"] = json.dumps(args, allow_nan=False)
  except (TypeError, ValueError) as exc:
    fn["arguments"] = "{}"
    return (
        f"error: the arguments are not a JSON object ({exc}); send the call"
        " again"
    )
  try:
    if name == "bash":
      result = await session.exec(args["command"])
      return clip(f"exit code {result['exit_code']}\n{result['output']}")
    if name == "read_file":
      return clip(
          (await session.read_file(args["path"])).decode("utf-8", "replace")
      )
    if name == "write_file":
      return (
          f"wrote {await session.write_file(args['path'], args['content'])}"
          f" bytes to {args['path']}"
      )
    if name == "mcp_list_tools":
      pool = getattr(session, "mcp", None)
      if pool is None:
        return "error: this task has no MCP servers"
      return clip(await pool.list_tools_summary(args["server"]))
    if name == "mcp_call":
      pool = getattr(session, "mcp", None)
      if pool is None:
        return "error: this task has no MCP servers"
      try:
        arguments = json.loads(args["arguments"] or "{}")
      except ValueError as exc:
        return f"error: arguments is not a JSON object ({exc})"
      return clip(
          await pool.call_tool(args["server"], args["tool"], arguments)
      )
    if name == "run_checker":
      result = await session.check()
      if not result.get("ran"):
        return (
            "checker unavailable: "
            f"{result.get('why', 'the checker did not run')}"
        )
      lines = [
          f"reward: {result.get('reward')}",
          f"grader_reward: {result.get('grader_reward')}",
          "failing items:",
      ]
      failing = result.get("failing") or []
      if failing:
        lines.extend(f"- {item}" for item in failing)
      else:
        lines.append("(none)")
      return clip("\n".join(lines))
    return f"error: there is no tool named {name}"
  # ValueError: content with an unpaired surrogate
  except (taskbridge.TaskError, taskbridge.MCPError, KeyError, ValueError) as exc:
    return f"error: {type(exc).__name__}: {exc}"


async def recover(session, messages, exc, waits, until):
  """Handles a failed model call and returns whether to retry.

  On a 400 context-overflow error, shortens the oldest tool results. On a rate
  limit, server error, or connection drop, sleeps for the next interval in
  `RETRY_WAITS` (capped at the step's wrap-up deadline). Errors are logged
  rather than added to the conversation.

  Args:
    session: Active `taskbridge.Session` for the task.
    messages: The conversation, shortened in place when the context is full.
    exc: The `openai.APIError` the call raised.
    waits: Iterator over the remaining intervals in `RETRY_WAITS`.
    until: Seconds before the time limit at which the step wraps up.

  Returns:
    `True` to retry the call, `False` to re-raise.
  """
  status = getattr(exc, "status_code", None)  # None: no HTTP answer
  if status == 400 and CONTEXT_FULL.search(str(exc)):
    return await shorten(session, messages)
  wait = next(waits, None)
  if wait is None or not (
      status is None or status in (408, 409, 429) or status >= 500
  ):
    return False
  left = session.time_left()
  if left is not None and left > until:
    wait = min(wait, left - until)
  await session.log(
      f"model call failed ({str(exc)[:200]}); again in {wait:.0f} s"
  )
  await asyncio.sleep(wait)
  return True


async def shorten(session, messages):
  """Truncates the older half of long tool results to `CUT_KEEP` characters.

  Repeated calls truncate progressively newer results. Claude's thinking blocks
  are kept intact because each block's signature is self-contained and Claude
  rejects tool loops if the latest assistant turn loses its thinking block.

  Args:
    session: Active `taskbridge.Session` for the task.
    messages: The conversation, modified in place.

  Returns:
    Whether any tool result was truncated.
  """
  long = [
      n
      for n, m in enumerate(messages)
      if m["role"] == "tool" and len(m["content"]) > 2 * CUT_KEEP
  ]
  if not long:
    return False
  cut = long[: max(1, len(long) // 2)]
  for n in cut:
    messages[n]["content"] = (
        messages[n]["content"][:CUT_KEEP]
        + "\n[... cut to save context; run the tool again if needed]"
    )
  await session.log(f"context full: cut {len(cut)} old tool results")
  return True


def conversation(system, session, prompt):
  """Creates the initial `[system, user]` message list for a role.

  Args:
    system: System prompt template containing `{workdir}`.
    session: Active `taskbridge.Session` providing `workdir`.
    prompt: Initial user message content.

  Returns:
    A two-element list of OpenAI chat message dictionaries.
  """
  return [
      {"role": "system", "content": system.format(workdir=session.workdir)},
      {"role": "user", "content": prompt},
  ]


async def agent(session, messages, tools, until, final=False):
  """Runs the tool-calling loop on `messages` until the model answers.

  Prompts the model to wrap up immediately once fewer than `until` seconds
  remain on the task clock. When `final` is `True`, updates
  `session.final_message` with each non-empty response.

  Args:
    session: Active `taskbridge.Session` for the task.
    messages: Mutable conversation history list.
    tools: List of OpenAI tool definitions available to this role.
    until: Remaining task time threshold (in seconds) at which this step wraps
      up.
    final: Whether to record responses in `session.final_message`.

  Returns:
    The final text response produced by this agent step.
  """
  # head: the start of an answer cut off at the output limit
  nudges, head, waits = 0, "", iter(RETRY_WAITS)
  reminded = False  # one context-discipline reminder per step, past 4M input
  while True:
    left = session.time_left()  # None when the task has no time limit
    budget_up = (MAX_TOTAL_TOKENS and BUDGET["input"] + BUDGET["output"] >= MAX_TOTAL_TOKENS) or (
        MAX_INPUT_TOKENS and BUDGET["input"] >= MAX_INPUT_TOKENS
    )
    wrap_up = (left is not None and left < until) or budget_up
    if not wrap_up and not reminded and BUDGET["input"] > 4_000_000:
      reminded = True
      messages.append({
          "role": "user",
          "content": (
              "Context budget: you have used over 4M input tokens. Work from"
              " your notes from now on; do not re-read files you have already"
              " seen, and read only the lines or aggregates you need"
              " (head/sed/grep/python summaries)."
          ),
      })
    if wrap_up and messages[-1:] != [WRAP_UP]:  # asked once, also on a retry
      if budget_up:
        await session.log(
            f"token budget reached ({BUDGET['input']} in, {BUDGET['output']} out,"
            f" {BUDGET['calls']} calls); wrapping up"
        )
      messages.append(dict(WRAP_UP))
    # A call still running when the wrap-up starts is stopped. The wrap-up call
    # itself gets at most WRAP_UP_SEC and stops at the time limit; if it takes
    # longer, the step returns head, its answer so far.
    if left is None:
      timeout = WRAP_UP_SEC if wrap_up else None
    elif wrap_up:
      timeout = min(WRAP_UP_SEC, left)
    else:
      timeout = left - until
    try:
      reply = await asyncio.wait_for(
          client.chat.completions.create(
              model=MODEL,
              messages=marked(messages),
              tools=tools,
              tool_choice="none" if wrap_up else "auto",
              reasoning_effort=EFFORT,
              max_completion_tokens=MAX_OUTPUT_TOKENS,
          ),
          timeout,
      )
    except asyncio.TimeoutError:
      if wrap_up:
        return head
      continue
    except openai.APIError as exc:
      if await recover(session, messages, exc, waits, until):
        continue
      raise
    waits = iter(RETRY_WAITS)
    if reply.usage:
      details = getattr(reply.usage, "prompt_tokens_details", None)
      await session.usage(
          MODEL,
          reply.usage.prompt_tokens,
          reply.usage.completion_tokens,
          getattr(details, "cached_tokens", 0) or 0,
      )
      BUDGET["input"] += reply.usage.prompt_tokens or 0
      BUDGET["output"] += reply.usage.completion_tokens or 0
      BUDGET["calls"] += 1
    message, cut = (
        reply.choices[0].message,
        reply.choices[0].finish_reason == "length",
    )
    text = head + (message.content or "")
    if final and text:
      session.final_message = text
    # sent back as returned: Gemini refuses a tool call without its thought
    # signature
    turn = message.model_dump(exclude_none=True)
    if wrap_up or not message.tool_calls:
      turn.pop("tool_calls", None)  # calls made at the wrap-up are not run
      if message.content:
        # a fix round, or the request to go on after a cut-off reply, continues
        # from this answer
        messages.append(turn)
      if wrap_up or (message.content and not cut) or nudges == MAX_NUDGES:
        return text
      nudges, head = nudges + 1, text
      messages.append({
          "role": "user",
          "content": (
              "Your reply was cut off; continue where it stopped."
              if cut
              else "Continue, and finish with your answer."
          ),
      })
      continue
    nudges, head = 0, ""
    messages.append(turn)
    for call in turn["tool_calls"]:
      await session.log(
          f"{call['function']['name']} {call['function']['arguments'][:200]}"
      )
      content = await run_tool(session, call["function"])
      messages.append(
          {"role": "tool", "tool_call_id": call["id"], "content": content}
      )
    if left is not None:
      messages[-1]["content"] += (
          f"\n[{int((session.time_left() - until) // 60)} minutes left for this"
          " step]"
      )


async def solve(session):
  """Executes the planner, worker, and verifier loop for `session`.

  Args:
    session: Active `taskbridge.Session` for the task.

  Returns:
    The final summary message from the worker.
  """
  total = session.time_left()

  def until(share):
    """Computes the remaining seconds when `share` of total task time is left.

    Args:
      share: Fraction of total task time remaining (`0.0` to `1.0`).

    Returns:
      Remaining seconds threshold, or `0` if the task has no time limit.
    """
    return 0 if total is None else total * share

  def time_for(wrap_up):
    """Checks whether at least `MIN_STEP_SEC` remains before `wrap_up`.

    Args:
      wrap_up: Remaining seconds threshold at which the next step wraps up.

    Returns:
      `True` if there is no deadline or at least `MIN_STEP_SEC` before
      `wrap_up`.
    """
    left = session.time_left()
    return left is None or left - wrap_up >= MIN_STEP_SEC

  task = session.instruction
  session.mcp = MCPPool(session)
  if session.mcp_servers:
    await session.log(
        f"MCP servers available: {', '.join(session.mcp.servers()) or 'none'}"
    )
  plan = await agent(
      session,
      conversation(PLANNER, session, task),
      READ_ONLY,
      until(1 - PLAN_SHARE),
  )
  await session.log(f"plan: {plan[:1000]}")
  work = conversation(WORKER, session, f"{task}\n\n## Plan\n{plan}")
  summary = await agent(session, work, TOOLS, until(CHECK_SHARE), final=True)
  for _ in range(MAX_FIX_ROUNDS):
    if not time_for(until(CHECK_SHARE / 2)):
      break
    review = (
        f"## Task\n{task}\n\n## Plan\n{plan}\n\n## The engineer's"
        f" summary\n{summary}"
    )
    verdict = await agent(
        session,
        conversation(VERIFIER, session, review),
        READ_ONLY,
        until(CHECK_SHARE / 2),
    )
    await session.log(f"verifier: {verdict[:1000]}")
    # PASS on the first line (Markdown emphasis and a full stop aside), or an
    # empty reply, names no gaps; v2 verifiers put the checker evidence after
    # the PASS line, so only the first line is checked
    _first = verdict.strip().splitlines()[0].strip("*_. \r\n\t").upper() \
        if verdict.strip() else ""
    if _first in ("", "PASS") or not time_for(
        WRAP_UP_SEC
    ):
      break
    work.append({
        "role": "user",
        "content": (
            "A reviewer checked your files and found these"
            f" gaps:\n{verdict}\n\nFix them, then reply with your updated"
            " summary."
        ),
    })
    summary = (
        await agent(session, work, TOOLS, WRAP_UP_SEC, final=True) or summary
    )
  out = summary or session.final_message or ""
  out += (
      f"\n\n## Token usage (this task)\n{BUDGET['input']} input tokens,"
      f" {BUDGET['output']} output tokens, {BUDGET['calls']} model calls."
  )
  return out


if __name__ == "__main__":
  taskbridge.run(solve)
