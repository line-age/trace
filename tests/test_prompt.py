"""build_prompt: the task prompt filled for the sheet, the prep summary (step 09) and the files the agent can open."""
import re
from pathlib import Path

import pytest

from lineage_trace import build_graph, start_input
from lineage_trace.nodes.build_prompt import (NO_INSTRUCTIONS, fill, instructions_block, prep_values, reference_values,
                                              summary_for_prompt)

TEMPLATE = Path(__file__).resolve().parents[1] / "prompts" / "generic-prompt-graph-v2.md"


def files_named_are_there(task: str, ws: Path):
    """every file the prompt names under prep/ is in the agent's folder (patterns: at least one file of each)"""
    for name in set(re.findall(r"`prep/([^`]+)`", task)):
        assert list(ws.glob("prep/" + name.replace("<ids>", "*").replace("<id>", "*"))), name


def test_fill_replaces_every_placeholder_once_and_refuses_unknown_ones():
    t = "<!-- for editors: {LABEL} -->\n# {LABEL}\n{PREP_SUMMARY}\n{INSTRUCTIONS}\n{\"lines\": []}"
    out = fill(t, dict(LABEL="m1", PREP_SUMMARY="#### Ink", INSTRUCTIONS="red is {LABEL}"))
    assert out == "# m1\n#### Ink\nred is {LABEL}\n{\"lines\": []}\n"       # a value is not read as a placeholder
    with pytest.raises(ValueError, match=r"\{STATES\}"):
        fill("{LABEL} {STATES}", dict(LABEL="m1"))
    # a template without {INSTRUCTIONS} still carries what the caller said; with nothing said, it adds nothing
    assert "## From the person who started this run\n\nred is gas" in fill("Find them.", dict(INSTRUCTIONS="red is gas"))
    assert fill("Find them.", dict(INSTRUCTIONS=NO_INSTRUCTIONS)) == "Find them.\n"


def test_summary_headings_go_below_the_prompts_own():
    assert summary_for_prompt("# Prep summary: x\n\n## Inputs\n\n- Map\n### keep") == "#### Inputs\n\n- Map\n### keep"


def test_the_prompt_is_filled_for_the_sheet(sheet, settings, no_models, tmp_path):
    legend = tmp_path / "legend.txt"
    legend.write_text("red = gas")
    settings.agent.mode = "skip"
    settings.agent.prompt_file = TEMPLATE
    graph = build_graph(settings)
    final = graph.invoke(start_input(sheet, settings, run_id="b1", instructions="red is gas", extra_files=[legend]),
                         {"configurable": {"thread_id": "b1"}})
    p = final["prompt"]
    task = Path(p["task"]).read_text()
    assert {"LABEL", "PREP_SUMMARY", "INSTRUCTIONS", "PREP_OUTPUTS", "FIND_LINES", "TILES"} <= set(p["placeholders"])
    assert not re.findall(r"\{[A-Z][A-Z0-9_]*\}", task) and "<!--" not in task
    assert task.startswith(f"# Find the pipelines on a historical map: {final['image']['map_id']}")
    assert "#### Ink colours" in task and "#### Tiles (06)" in task and "Not measured: no state or county file" in task
    # no reference files: the prompt is v1's, word for word, filled with the same measurements
    assert "Reference lines" not in task and "on_county_line" not in task and "`07_offset`" not in task
    values = dict(LABEL=final["image"]["map_id"], PREP_SUMMARY=summary_for_prompt(Path(p["summary"]).read_text()),
                  INSTRUCTIONS=instructions_block("red is gas", ["legend.txt"]),
                  **prep_values(final["prep"], p["summary"]), **reference_values(final, settings))
    assert task == fill(TEMPLATE.with_name("generic-prompt-graph-v1.md").read_text(), values)
    assert "that person's reading" in task and "red is gas" in task and "`inputs/legend.txt`" in task
    run_dir = Path(final["run_dir"])
    assert p["summary"] == str(run_dir / "prep" / "09_summary" / "summary.md")
    ws = Path(p["workspace"])
    assert (ws / "prep" / "04_colours" / "palette.png").is_file() and (ws / "prep" / "09_summary" / "summary.md").is_file()
    assert not list((ws / "prep").rglob("*.np[yz]")) and not list((ws / "prep").rglob("step.json"))
    files_named_are_there(task, ws)
    assert "| `09_summary` |" in task and "(`ink_id`) inside the map face (`min_face_share`)" in task


def test_without_prep_the_prompt_says_so(sheet, settings, no_models):
    settings.agent.mode = "skip"
    settings.agent.prompt_file = TEMPLATE
    settings.prep.enabled = False
    final = build_graph(settings).invoke(start_input(sheet, settings, run_id="b2"), {"configurable": {"thread_id": "b2"}})
    task = Path(final["prompt"]["task"]).read_text()
    assert "No prep measurements for this run" in task and NO_INSTRUCTIONS in task
    assert final["prompt"]["summary"] is None and final["prompt"]["prep_files_copied"] == 0
    # nothing points at prep files or at the prep's columns as filters: min_face_share would drop every line
    assert "`prep/" not in task and "min_face_share" not in task and "`map_overview.jpg`" in task
    assert "No measurements of the sheet were made" in task


def test_after_a_failed_prep_step_the_prompt_names_only_what_is_there(sheet, settings, no_models, monkeypatch):
    from lineage_trace import prep

    def broken(ctx):
        raise RuntimeError("no colours today")
    monkeypatch.setattr(prep, "STEPS", [(n, broken if n == "04_colours" else f) for n, f in prep.STEPS])
    settings.agent.mode = "skip"
    settings.agent.prompt_file = TEMPLATE
    final = build_graph(settings).invoke(start_input(sheet, settings, run_id="b5"), {"configurable": {"thread_id": "b5"}})
    task = Path(final["prompt"]["task"]).read_text()
    files_named_are_there(task, Path(final["prompt"]["workspace"]))
    assert "Prep step 04_colours failed (RuntimeError: no colours today)" in task
    assert "| `03_frame` |" in task and "| `04_colours` |" not in task and "| `09_summary` |" not in task
    assert "`ink_id`" not in task and "min_face_share" in task           # the face is there, the colours are not


def test_a_missing_template_stops_only_a_run_with_the_agent(sheet, settings, no_models, tmp_path):
    settings.agent.prompt_file = tmp_path / "no-such-prompt.md"
    settings.agent.mode = "skip"
    final = build_graph(settings).invoke(start_input(sheet, settings, run_id="b3"), {"configurable": {"thread_id": "b3"}})
    assert final["stage"] == "completed" and final["prompt"]["task"] is None
    assert any("template not found" in w for w in final["warnings"])
    assert final["prompt"]["summary"] and not (Path(final["prompt"]["workspace"]) / "prompt_task.md").exists()

    settings.agent.mode = "claude"
    graph = build_graph(settings, agent_runner=lambda *a: pytest.fail("the agent must not start without its prompt"))
    with pytest.raises(FileNotFoundError, match="task prompt for the agent not found"):
        graph.invoke(start_input(sheet, settings, run_id="b4"), {"configurable": {"thread_id": "b4"}})
