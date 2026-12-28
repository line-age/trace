"""The workflow as a stateful LangGraph graph.

    START -> load_image -+-> preprocess_lines ----------------------+
                         |                                           v
                         +-> preprocess_text -> extract_text -> extract_lines -> build_prompt -> identify_pipelines
                                                                                                       |
                                                                                    END <- package_results

The two preprocessing nodes run side by side: lines and text need different preprocessing (an ink mask of the whole
sheet for lines; tiled page variants for the OCR). The line tracer removes lettering with the boxes the text stage
finds, so `extract_lines` starts when both `preprocess_lines` and `extract_text` are done. `build_prompt` fills the
agent's task prompt with what was measured; `identify_pipelines` is the one node that calls the model.

    from lineage_trace import Settings, build_graph, start_input, current_stage
    settings = Settings.load("trace.yaml")
    graph = build_graph(settings)
    cfg = {"configurable": {"thread_id": "my-run"}}
    final = graph.invoke(start_input("sheet.tif", settings, run_id="my-run"), cfg)
    final["result"]["gpkg"]            # the GeoPackage
    current_stage(graph, cfg)          # "completed"; while it runs: "extracting_text", ...

State is checkpointed after every stage (in memory by default; pass any LangGraph checkpointer to keep it elsewhere),
so `graph.get_state(cfg)` always tells where a run is, and a run that failed continues with `graph.invoke(None, cfg)`.
"""
from __future__ import annotations

import functools
import json
import time
from pathlib import Path

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from .nodes import (build_prompt, extract_lines, extract_text, identify_pipelines, load_image, package_results,
                    preprocess_lines, preprocess_text)
from .raster import map_id
from .settings import Settings
from .state import NODE_STAGE, STAGES, TraceState
from .status import init_status, read_status, tracked


def build_graph(settings: Settings, checkpointer=None, agent_runner=None):
    """compile the workflow. `checkpointer`: a LangGraph checkpointer (default: in memory).
    `agent_runner`: replaces the Claude Agent SDK call (tests); same signature as agent.runner.run_claude."""
    def node(name, mod, **kw):
        return tracked(name)(functools.partial(mod.run, settings=settings, **kw))

    g = StateGraph(TraceState)
    g.add_node("load_image", node("load_image", load_image))
    g.add_node("preprocess_lines", node("preprocess_lines", preprocess_lines))
    g.add_node("preprocess_text", node("preprocess_text", preprocess_text))
    g.add_node("extract_text", node("extract_text", extract_text))
    g.add_node("extract_lines", node("extract_lines", extract_lines))
    g.add_node("build_prompt", node("build_prompt", build_prompt))
    g.add_node("identify_pipelines", node("identify_pipelines", identify_pipelines, runner=agent_runner))
    g.add_node("package_results", node("package_results", package_results))

    g.add_edge(START, "load_image")
    g.add_edge("load_image", "preprocess_lines")
    g.add_edge("load_image", "preprocess_text")
    g.add_edge("preprocess_text", "extract_text")
    g.add_edge(["preprocess_lines", "extract_text"], "extract_lines")      # waits for both
    g.add_edge("extract_lines", "build_prompt")
    g.add_edge("build_prompt", "identify_pipelines")
    g.add_edge("identify_pipelines", "package_results")
    g.add_edge("package_results", END)
    return g.compile(checkpointer=checkpointer if checkpointer is not None else InMemorySaver())


def map_date_value(v) -> int | None:
    """the map's date as yyyymmdd (an int), from 19240101, "19240101" or "1924-01-01"; None for None or ''"""
    if v is None or v == "":
        return None
    s = str(v).replace("-", "").replace("/", "").strip()
    if len(s) != 8 or not s.isdigit():
        raise ValueError(f"map date must be yyyymmdd (e.g. 19240101), not {v!r}")
    return int(s)


def start_input(image_path: str | Path, settings: Settings, run_id: str | None = None, instructions: str = "",
                extra_files: list[str] | tuple = (), states: str | Path | None = None,
                counties: str | Path | None = None, map_date: int | str | None = None) -> dict:
    """the state a run starts from. Creates the run folder `<work_dir>/runs/<run_id>` and its status.json.

    states / counties: optional files of reference lines (any vector format GDAL reads; polygons or lines). `states`
    defaults to the setting lines.state_borders. map_date: yyyymmdd; keeps only the records of a dated file (START* /
    END* fields) that are valid on that date. A file that is given but missing stops the run here."""
    image_path = Path(image_path).expanduser().resolve()
    if not image_path.is_file():
        raise FileNotFoundError(image_path)
    support = {}
    for name, f in (("states", states or settings.lines.state_borders), ("counties", counties)):
        if f:
            f = Path(f).expanduser().resolve()
            if not f.exists():
                raise FileNotFoundError(f"{name} file not found: {f}")
            support[name] = str(f)
    map_date = map_date_value(map_date)
    run_id = run_id or f"{map_id(image_path)}-{time.strftime('%Y%m%d-%H%M%S')}"
    run_dir = settings.work_dir / "runs" / run_id
    init_status(run_dir, run_id, str(image_path))
    inp = dict(image_path=str(image_path), run_id=run_id, run_dir=str(run_dir), instructions=instructions or "",
               extra_files=[str(Path(f).expanduser().resolve()) for f in extra_files],
               support_files=support, map_date=map_date,
               stage="received", stages={}, warnings=[])
    (run_dir / "input.json").write_text(json.dumps(dict(inp, settings=settings.as_dict()), indent=1))
    return inp


def current_stage(graph, config) -> dict:
    """where a run is, from the graph's own state: the stage, the node(s) about to run or running, and what is done.
    `stage` is one of state.STAGES, or "failed" when a node of the pending step raised."""
    snap = graph.get_state(config)
    values = snap.values or {}
    done = values.get("stages", {})
    if snap.next:
        stage = max((NODE_STAGE[n] for n in snap.next), key=STAGES.index)
        if values.get("run_dir") and read_status(values["run_dir"]).get("stage") == "failed":
            stage = "failed"
    else:
        stage = values.get("stage", "received")
    return dict(stage=stage, next=list(snap.next), completed=list(done), warnings=values.get("warnings", []))
