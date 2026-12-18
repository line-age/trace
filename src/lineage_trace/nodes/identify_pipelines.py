"""Node 5 - identify_pipelines: the agent decides which of the traced lines are oil and gas pipelines.

Input: the through-lines and junction pieces of extract_lines, the labels of extract_text, the map itself, the
caller's task prompt (settings.agent.prompt_file), the per-sheet instructions and extra files of this run.
Output: `agent/decisions.json` (see agent/decisions.py): pipelines as lists of line ids with attributes.
The agent selects, labels and joins; geometry stays the tracer's.

agent.mode = skip leaves the decision file empty, so the result holds the candidate lines and the text only."""
from __future__ import annotations

from pathlib import Path

from ..agent import workspace
from ..agent.tools import ToolBox
from ..status import progress

CONTRACT = Path(__file__).resolve().parents[1] / "agent" / "contract.md"


def prompts(state: dict, settings, tb: ToolBox) -> tuple[str, str]:
    """(system prompt, first message). System: the fixed contract. Message: the caller's task prompt, then what the
    caller said about this sheet, then the files they gave."""
    w, h = tb.size
    system = CONTRACT.read_text().format(
        width=w, height=h, megapixels=state["image"]["megapixels"], km_per_px=state["image"]["km_per_px"],
        map_id=state["image"]["map_id"], n_lines=len(tb.lines), n_junction=len(tb.junction), n_text=len(tb.text))
    pf = Path(settings.agent.prompt_file)
    if not pf.is_file():
        raise FileNotFoundError(f"task prompt for the agent not found: {pf} (settings: agent.prompt_file)")
    parts = [pf.read_text().strip()]
    if (state.get("instructions") or "").strip():
        parts.append("## About this sheet\n\n" + state["instructions"].strip())
    files = [Path(f).name for f in state.get("extra_files") or []]
    if files:
        parts.append("## Files for this sheet\n\n" + "\n".join(f"- `inputs/{f}`" for f in files))
    n = len(tb.store.data["pipelines"])
    if n:
        parts.append(f"## Earlier attempt\n\n{n} pipelines are already recorded from an earlier, unfinished attempt on "
                     "this sheet. Start with `list_pipelines`, check them, and continue from there.")
    return system, "\n\n".join(parts)


def run(state: dict, settings, runner=None) -> dict:
    ws = workspace.build(state, settings)
    tb = ToolBox(ws, state["image_path"], state["lines"]["json"], state["text"]["json"], settings.agent.view_max_px)
    if settings.agent.mode == "skip":
        meta = dict(mode="skip")
    else:
        system, message = prompts(state, settings, tb)
        (ws / "prompt_system.md").write_text(system)
        (ws / "prompt_task.md").write_text(message)
        if runner is None:
            from ..agent.runner import run_claude as runner
        cap = f"stops at {settings.agent.max_turns} turns" if settings.agent.max_turns else "no turn limit"
        meta = runner(ws, tb, system, message, settings,
                      lambda steps, n: progress(state, "identify_pipelines", steps, 0, f"agent steps so far, {n} pipelines recorded ({cap})"))
        meta = dict(meta, mode="claude", model=settings.agent.model, finish_called=bool(tb.store.finished))
        if meta.get("is_error") and not tb.store.data["pipelines"]:
            why = "; ".join(meta.get("errors") or []) or meta.get("final_message") or meta.get("subtype")
            hint = " - set ANTHROPIC_API_KEY, or log in to Claude Code on this machine" if "log" in str(why).lower() else ""
            raise RuntimeError(f"the agent could not do its work and recorded nothing: {why}{hint}")
    out = dict(agent=dict(meta, workspace=str(ws), decisions=str(ws / "decisions.json"),
                          n_pipelines=len(tb.store.data["pipelines"]), summary=tb.store.data.get("summary", "")))
    if meta.get("is_error"):
        out["warnings"] = [f"agent stopped early ({meta.get('subtype')}); the {out['agent']['n_pipelines']} pipelines recorded until then are kept"]
    elif meta.get("mode") == "claude" and not tb.store.finished:
        out["warnings"] = ["agent ended without calling finish; its recorded pipelines are kept"]
    return out
