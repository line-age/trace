"""Runs the agent with the Claude Agent SDK (`claude-agent-sdk`).

The agent works in its workspace folder with three read-only file tools (Read, Glob, Grep; kept inside the workspace
by a hook) and the tool box of tools.py as an in-process MCP server. Nothing else is available to it: no shell unless
`agent.allow_python` is set, no web, no editing of files, no settings or CLAUDE.md from the machine it runs on.

Authentication is the SDK's: the ANTHROPIC_API_KEY environment variable (or a Claude Code login on the machine)."""
from __future__ import annotations

import asyncio
import importlib.util
import json
import time
from pathlib import Path

from .tools import ToolBox, sdk_server


def _inside(ws: Path, p: str) -> bool:
    q = Path(p)
    q = (q if q.is_absolute() else ws / q).resolve()
    return q == ws.resolve() or ws.resolve() in q.parents


def _brief(x, n=600):
    s = x if isinstance(x, str) else json.dumps(x, default=str)
    return s if len(s) <= n else s[:n] + f"... (+{len(s) - n} chars)"


async def _run(ws: Path, tb: ToolBox, system_prompt: str, user_prompt: str, settings, on_step) -> dict:
    from claude_agent_sdk import (AssistantMessage, ClaudeAgentOptions, ClaudeSDKClient, HookMatcher, ResultMessage,
                                  TextBlock, ToolResultBlock, ToolUseBlock, UserMessage)
    ag = settings.agent
    server, tool_names = sdk_server(tb)
    builtin = ["Read", "Glob", "Grep"] + (["Bash"] if ag.allow_python else [])

    async def stay_inside(input_data, tool_use_id, context):
        ti = input_data.get("tool_input") or {}
        for key in ("file_path", "path"):
            if ti.get(key) and not _inside(ws, str(ti[key])):
                return {"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny",
                                               "permissionDecisionReason": "only files in the working folder can be read"}}
        return {}

    options = ClaudeAgentOptions(
        system_prompt=system_prompt, cwd=str(ws), tools=builtin, allowed_tools=builtin + tool_names,
        mcp_servers={"trace": server}, strict_mcp_config=True, permission_mode="dontAsk", setting_sources=[],
        hooks={"PreToolUse": [HookMatcher(matcher="Read|Glob|Grep", hooks=[stay_inside])]},
        max_turns=ag.max_turns, max_budget_usd=ag.max_budget_usd, model=ag.model, effort=ag.effort,
        max_buffer_size=int(ag.max_message_mb) * 1024 * 1024)       # SDK default: 1 MB, too small for map pictures
    result, steps, t0 = None, 0, time.time()
    with open(ws / "transcript.jsonl", "a") as log:
        def write(**rec):
            log.write(json.dumps(dict(t=round(time.time() - t0, 1), **rec), default=str) + "\n")
            log.flush()

        write(kind="start", model=ag.model, tools=builtin + tool_names)
        async with ClaudeSDKClient(options=options) as client:
            await client.query(user_prompt)
            async for msg in client.receive_response():
                if isinstance(msg, AssistantMessage):
                    for b in msg.content:
                        if isinstance(b, TextBlock):
                            write(kind="text", text=b.text)
                        elif isinstance(b, ToolUseBlock):
                            steps += 1
                            write(kind="tool", name=b.name, input=b.input)
                            on_step(steps, len(tb.store.data["pipelines"]))
                elif isinstance(msg, UserMessage) and isinstance(msg.content, list):
                    for b in msg.content:
                        if isinstance(b, ToolResultBlock):
                            c = b.content
                            if isinstance(c, list):          # pictures are not copied into the log
                                c = [x if x.get("type") != "image" else {"type": "image"} for x in c if isinstance(x, dict)]
                            write(kind="result", error=bool(b.is_error), content=_brief(c))
                elif isinstance(msg, ResultMessage):
                    result = msg
                    write(kind="end", subtype=msg.subtype, is_error=msg.is_error, turns=msg.num_turns,
                          cost_usd=msg.total_cost_usd, result=_brief(msg.result or "", 2000))
    if result is None:
        raise RuntimeError("the agent ended without a result message")
    return dict(subtype=result.subtype, is_error=bool(result.is_error), turns=result.num_turns, tool_calls=steps,
                cost_usd=result.total_cost_usd, seconds=round(time.time() - t0, 1), session_id=result.session_id,
                final_message=(result.result or "")[:4000], errors=list(result.errors or []))


def run_claude(ws: Path, tb: ToolBox, system_prompt: str, user_prompt: str, settings, on_step=lambda steps, n: None) -> dict:
    """run the agent to its end; returns facts about the run (turns, cost, final message). The decisions are in the
    tool box's store (`decisions.json`)."""
    if importlib.util.find_spec("claude_agent_sdk") is None:
        raise RuntimeError("agent.mode is 'claude' but claude-agent-sdk is not installed (pip install claude-agent-sdk)")
    return asyncio.run(_run(Path(ws), tb, system_prompt, user_prompt, settings, on_step))
