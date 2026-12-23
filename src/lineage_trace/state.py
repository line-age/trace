"""The state of the workflow.

The state carries paths and small facts only. Images, masks and vectors live as files in the run folder
(`run_dir`), so a checkpoint stays small and any stage can be inspected or re-run from what is on disk.

Where the graph is: `stage` (the last stage that finished), `stages` (every node with status and timing), and, while
a node is running, `status.json` in the run folder (see status.py)."""
from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

# the stages in order; a run is always in exactly one of them
STAGES = ["received", "loading_image", "preprocessing", "extracting_text", "extracting_lines", "building_prompt",
          "identifying_pipelines", "packaging_results", "completed"]
FAILED = "failed"

# which stage a node belongs to (the two preprocessing nodes run side by side in one stage)
NODE_STAGE = {
    "load_image": "loading_image",
    "preprocess_lines": "preprocessing",
    "preprocess_text": "preprocessing",
    "extract_text": "extracting_text",
    "extract_lines": "extracting_lines",
    "build_prompt": "building_prompt",
    "identify_pipelines": "identifying_pipelines",
    "package_results": "packaging_results",
}


def _furthest(a: str, b: str) -> str:
    """reducer for `stage`: two nodes finishing in the same step both report; keep the later stage"""
    if a not in STAGES:            # nothing reported yet
        return b
    if b not in STAGES:
        return a
    return a if STAGES.index(a) >= STAGES.index(b) else b


def _merge(a: dict, b: dict) -> dict:
    return {**(a or {}), **(b or {})}


class TraceState(TypedDict, total=False):
    # ---- input
    image_path: str                # the georeferenced image
    run_id: str
    run_dir: str                   # folder of this run (set by `start_input`)
    instructions: str              # which symbols mean what on this sheet, in words ("dotted red is gas, ...")
    extra_files: list[str]         # files handed to the agent as they are (legend crop, company index, notes ...)
    support_files: dict[str, str]  # reference lines: "states", "counties" -> path (optional; see start_input)
    map_date: int | None           # the map's date as yyyymmdd, if known: filters dated county files

    # ---- where the graph is
    stage: Annotated[str, _furthest]
    stages: Annotated[dict[str, dict[str, Any]], _merge]       # node -> status, started, finished, seconds
    warnings: Annotated[list[str], operator.add]

    # ---- what each node produced
    image: dict[str, Any]          # load_image: map_id, width, height, crs, transform, km_per_px, valid_share
    sheet: dict[str, Any]          # load_image: printing_screens, line_width_px, colour_share
    line_prep: dict[str, Any]      # preprocess_lines: ink mask file, scale, max_width
    prep: dict[str, Any]           # preprocess_lines: the kit's prep steps (prep/<NN_step>/): files, steps done, error
    text_prep: dict[str, Any]      # preprocess_text: profile, pass specs, tiles, page-variant files
    text: dict[str, Any]           # extract_text: label objects, raw boxes, counts
    lines: dict[str, Any]          # extract_lines: pieces, through-lines, junction pieces, counts
    prompt: dict[str, Any]         # build_prompt: the agent's folder, the filled task prompt, the prep summary
    agent: dict[str, Any]          # identify_pipelines: decision file, counts, cost
    result: dict[str, Any]         # package_results: the GeoPackage, its layers, counts
