"""The whole graph on a synthetic sheet: wiring, stages, the agent's tools, the GeoPackage."""
import json
from pathlib import Path

import cv2
import geopandas as gpd
import numpy as np
import pytest

from lineage_trace import build_graph, current_stage, read_status, start_input
from lineage_trace.raster import NotGeoreferenced
from lineage_trace.state import STAGES


def scripted_agent(ws, tb, system_prompt, user_prompt, settings, on_step):
    """stands in for the Claude Agent SDK call: uses the same tool box an agent would"""
    assert "Geometry comes from the tracer only" in system_prompt and "Find the pipelines." in user_prompt
    assert "red is gas" in user_prompt and "inputs/legend.txt" in user_prompt and "the person who started" in user_prompt
    assert (Path(ws) / "inputs" / "legend.txt").read_text() == "red = gas"
    jpg, caption = tb.view_map(overlay="lines")
    assert cv2.imdecode(np.frombuffer(jpg, np.uint8), 1) is not None and "through-lines" in caption
    red = [int(r.split(",")[0]) for r in tb.find_lines(color_name="red", min_length_px=100).splitlines()[2:]]
    black = [int(r.split(",")[0]) for r in tb.find_lines(color_name="black", min_length_px=100).splitlines()[2:]]
    assert red and black
    assert "LOUISVILLE" in tb.find_text(kind="place").upper()
    assert "labels next to it" in tb.line_details(red[:1])
    out = tb.set_pipelines([dict(line_ids=red, commodity="gas", status="existing", label="34", confidence=0.9,
                                 evidence="red solid line", attributes=dict(diameter_in=24)),
                            dict(line_ids=[black[0], 9999], commodity="oil")])
    assert "recorded 2" in out and "9999 does not exist" in out
    spare = [i for i in range(len(tb.lines)) if i not in red + [black[0]]]
    out = tb.set_uncertain([dict(line_ids=spare[:1], reason="thin black line, not in the legend - for user review"),
                            dict(line_ids=red[:1], reason="clashes with a pipeline")])
    assert "recorded 1 uncertain" in out and "belongs to pipeline" in out
    jpg, caption = tb.view_map(0, 300, 900, 700, overlay="pipelines")
    assert "pipelines here" in caption and "uncertain lines orange" in caption
    assert "1 uncertain entries recorded" in tb.list_pipelines()
    on_step(5, 2)
    tb.finish("two pipelines; the rest is not pipeline")
    return dict(subtype="success", is_error=False, turns=3, tool_calls=5, cost_usd=0.0, final_message="done")


def test_whole_graph(sheet, settings, no_models, tmp_path):
    legend = tmp_path / "legend.txt"
    legend.write_text("red = gas")
    graph = build_graph(settings, agent_runner=scripted_agent)
    cfg = {"configurable": {"thread_id": "t1"}}
    inp = start_input(sheet, settings, run_id="t1", instructions="red is gas", extra_files=[legend])
    assert current_stage(graph, cfg)["stage"] == "received" and read_status(inp["run_dir"])["stage"] == "received"

    seen, order = [], []
    for mode, chunk in graph.stream(inp, cfg, stream_mode=["updates", "custom"]):
        if mode == "updates":
            order += list(chunk)
            seen.append(current_stage(graph, cfg)["stage"])
    # the two preprocessing nodes run in the same step, after loading and before any extraction
    assert order[0] == "load_image" and set(order[1:3]) == {"preprocess_lines", "preprocess_text"}
    assert order[3:] == ["extract_text", "extract_lines", "build_prompt", "identify_pipelines", "package_results"]
    assert [STAGES.index(s) for s in seen] == sorted(STAGES.index(s) for s in seen) and seen[-1] == "completed"

    final = graph.get_state(cfg).values
    assert final["stage"] == "completed" and set(final["stages"]) == set(order)
    assert all(v["status"] == "completed" for v in final["stages"].values())
    status = read_status(inp["run_dir"])
    assert status["stage"] == "completed" and status["running"] == [] and len(status["nodes"]) == 8
    assert status["nodes"]["identify_pipelines"]["progress"]["done"] == 5

    assert final["image"]["crs"] == "EPSG:4326" and final["sheet"]["printing_screens"] is False
    assert final["text"]["by_kind"] == {"number": 1, "place": 1}             # the lone letter is not a label
    assert final["lines"]["n_through_lines"] >= 4
    assert any("9999 does not exist" in w for w in final["warnings"]) is False     # the tool refused it at once

    gpkg = final["result"]["gpkg"]
    pipes = gpd.read_file(gpkg, layer="pipelines")
    assert len(pipes) == 2 and set(pipes.commodity) == {"gas", "oil"} and pipes.crs.to_epsg() == 4326
    assert set(pipes.geom_type) == {"MultiLineString"}
    gas = pipes[pipes.commodity == "gas"].iloc[0]
    assert gas.label == "34" and json.loads(gas.attributes) == {"diameter_in": 24} and gas.length_km > 50
    # the red line runs from (80, 560) to (820, 420) px: its geometry must sit there in map coordinates
    x0, y0, x1, y1 = gas.geometry.bounds
    assert x0 == pytest.approx(-86.2 + 0.080, abs=0.01) and x1 == pytest.approx(-86.2 + 0.820, abs=0.01)
    assert y1 == pytest.approx(38.6 - 0.420, abs=0.01) and y0 == pytest.approx(38.6 - 0.560, abs=0.01)
    text = gpd.read_file(gpkg, layer="text")
    assert sorted(text.text.str.lower()) == ["34", "louisville"]            # LOUISVILE corrected by the gazetteer
    cand = gpd.read_file(gpkg, layer="candidate_lines")
    assert len(cand) == final["lines"]["n_through_lines"] and cand.pipeline_id.notna().sum() == len(json.loads(gas.source_line_ids)) + 1
    assert Path(final["agent"]["decisions"]).exists() and final["agent"]["finish_called"] is True
    unc = gpd.read_file(gpkg, layer="uncertain")
    assert len(unc) == 1 and unc.reason.iloc[0].endswith("for user review") and final["result"]["n_uncertain"] == 1
    assert cand.uncertain_id.notna().sum() == 1


def test_agent_skipped_gives_candidates_only(sheet, settings, no_models):
    settings.agent.mode = "skip"
    graph = build_graph(settings)
    cfg = {"configurable": {"thread_id": "t2"}}
    final = graph.invoke(start_input(sheet, settings, run_id="t2"), cfg)
    assert final["stage"] == "completed" and final["agent"]["mode"] == "skip"
    assert final["result"]["layers"]["pipelines"] == 0 and final["result"]["layers"]["candidate_lines"] >= 4
    assert len(gpd.read_file(final["result"]["gpkg"], layer="pipelines")) == 0
    assert final["result"]["layers"]["uncertain"] == 0
    assert Path(final["prompt"]["task"]).is_file()           # the prompt is built even when no agent runs


def test_failure_is_visible_and_the_run_continues_from_the_failed_stage(sheet, settings, no_models):
    calls = []

    def flaky(ws, tb, system_prompt, user_prompt, settings, on_step):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("no credentials")
        tb.set_pipelines([dict(line_ids=[0])])
        tb.finish("ok")
        return dict(subtype="success", is_error=False)

    graph = build_graph(settings, agent_runner=flaky)
    cfg = {"configurable": {"thread_id": "t3"}}
    inp = start_input(sheet, settings, run_id="t3")
    with pytest.raises(RuntimeError, match="no credentials"):
        graph.invoke(inp, cfg)
    st = read_status(inp["run_dir"])
    assert st["stage"] == "failed" and st["failed"] == ["identify_pipelines"] and "no credentials" in st["nodes"]["identify_pipelines"]["error"]
    where = current_stage(graph, cfg)
    assert where["stage"] == "failed" and where["next"] == ["identify_pipelines"] and "extract_lines" in where["completed"]
    final = graph.invoke(None, cfg)                      # continue: extraction is not repeated
    assert final["stage"] == "completed" and final["result"]["n_pipelines"] == 1 and len(calls) == 2
    assert read_status(inp["run_dir"])["stage"] == "completed"


def test_image_without_georeferencing_is_refused(settings, tmp_path, no_models):
    png = tmp_path / "plain.png"
    cv2.imwrite(str(png), np.full((300, 300, 3), 255, np.uint8))
    graph = build_graph(settings)
    inp = start_input(png, settings, run_id="t4")
    with pytest.raises(NotGeoreferenced):
        graph.invoke(inp, {"configurable": {"thread_id": "t4"}})
    assert read_status(inp["run_dir"])["stage"] == "failed"
