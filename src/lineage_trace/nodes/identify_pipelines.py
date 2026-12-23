"""Node 6 - identify_pipelines: the agent decides which of the traced lines are oil and gas pipelines. The one node
that calls the model.

Input: the agent's folder and task prompt that build_prompt wrote (`agent/`, `agent/prompt_task.md`), the
through-lines and junction pieces of extract_lines, the labels of extract_text, the map itself.
Output: `agent/decisions.json` (see agent/decisions.py): pipelines as lists of line ids with attributes, and the
lines the agent left out or doubted (`uncertain`). The agent selects, labels and joins; geometry stays the tracer's.

agent.mode = skip leaves the decision file empty, so the result holds the candidate lines and the text only."""
from __future__ import annotations

from pathlib import Path

from ..agent.tools import ToolBox
from ..status import progress

CONTRACT = Path(__file__).resolve().parents[1] / "agent" / "contract.md"


def contract_parts(tb: ToolBox) -> dict[str, str]:
    """the parts of the contract that name what only a run with reference files has (a counties file: the column
    `on_county_line`; a states or counties file: prep step 07). Without them the contract is the one of phase 2."""
    flags = "`on_state_border` (it follows a modern state\n  border or coast: usually not a pipeline),"
    if tb.has_county:
        flags += " `on_county_line` (it follows a county line of the\n  run's counties file: look at it before you record it),"
    return dict(line_flags=flags, prep_offset="`07_offset`, " if (tb.ws / "prep" / "07_offset").is_dir() else "")


def prompts(state: dict, settings, tb: ToolBox) -> tuple[str, str]:
    """(system prompt, first message). System: the fixed contract. Message: the task prompt build_prompt filled for
    this sheet (it holds the caller's instructions and files), and a note if an earlier attempt left decisions."""
    w, h = tb.size
    system = CONTRACT.read_text().format(
        width=w, height=h, megapixels=state["image"]["megapixels"], km_per_px=state["image"]["km_per_px"],
        map_id=state["image"]["map_id"], n_lines=len(tb.lines), n_junction=len(tb.junction), n_text=len(tb.text),
        **contract_parts(tb))
    parts = [Path(state["prompt"]["task"]).read_text().strip()]
    n, u = len(tb.store.data["pipelines"]), len(tb.store.data["uncertain"])
    if n or u:
        parts.append(f"## Earlier attempt\n\n{n} pipelines and {u} uncertain entries are already recorded from an "
                     "earlier, unfinished attempt on this sheet. Start with `list_pipelines`, check them, and continue "
                     "from there.")
    return system, "\n\n".join(parts)


def run(state: dict, settings, runner=None) -> dict:
    ws = Path(state["prompt"]["workspace"])
    tb = ToolBox(ws, state["image_path"], state["lines"]["json"], state["text"]["json"], settings.agent.view_max_px)
    if settings.agent.mode == "skip":
        meta = dict(mode="skip")
    else:
        system, message = prompts(state, settings, tb)
        (ws / "prompt_system.md").write_text(system)
        (ws / "prompt_sent.md").write_text(message)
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
                          n_pipelines=len(tb.store.data["pipelines"]), n_uncertain=len(tb.store.data["uncertain"]),
                          summary=tb.store.data.get("summary", "")))
    if meta.get("is_error"):
        out["warnings"] = [f"agent stopped early ({meta.get('subtype')}); the {out['agent']['n_pipelines']} pipelines recorded until then are kept"]
    elif meta.get("mode") == "claude" and not tb.store.finished:
        out["warnings"] = ["agent ended without calling finish; its recorded pipelines are kept"]
    return out
