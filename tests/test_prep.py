"""The prompt kit's prep steps inside preprocess_lines, on the synthetic sheet (black and red lines on paper) with a
neat line drawn round it, as printed maps have. On the sheet without one, see the last test."""
import csv
import json
from pathlib import Path

import cv2
import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from conftest import H, ORIGIN, W, draw_sheet
from lineage_trace import build_graph, start_input
from lineage_trace.prep import STEPS


@pytest.fixture()
def framed(tmp_path) -> Path:
    """the synthetic sheet with a neat line 20 px inside its edge"""
    path = tmp_path / "framed.tif"
    img = draw_sheet()
    cv2.rectangle(img, (20, 20), (W - 21, H - 21), (25, 25, 25), 3)
    with rasterio.open(path, "w", driver="GTiff", height=H, width=W, count=3, dtype="uint8", crs="EPSG:4326",
                       transform=from_origin(*ORIGIN[:2], ORIGIN[2], ORIGIN[2])) as dst:
        dst.write(np.transpose(img, (2, 0, 1)))
    return path


def run(sheet, settings, run_id):
    settings.agent.mode = "skip"
    graph = build_graph(settings)
    return graph.invoke(start_input(sheet, settings, run_id=run_id), {"configurable": {"thread_id": run_id}})


def test_prep_runs_every_step_into_the_run_folder(framed, settings, no_models):
    final = run(framed, settings, "p1")
    prep = final["prep"]
    assert prep["error"] is None and prep["steps"] == [name for name, _ in STEPS]
    root = Path(final["run_dir"]) / "prep"
    assert prep["dir"] == str(root) and (root / "log.md").exists()
    for name, _ in STEPS:                                  # the kit's layout: one folder per step, with step.json
        assert json.loads((root / name / "step.json").read_text())["step"] == name
    clusters = json.loads((root / "04_colours" / "clusters.json").read_text())["colours"]
    assert len(clusters) >= 2                              # black and red at least
    tiles = [r for r in csv.DictReader(open(root / "06_tiles" / "crops.csv")) if r["purpose"] == "tile"]
    assert tiles and not (root / "06_tiles" / "tiles").exists()       # the grid, without tile images


def test_lines_carry_ink_and_map_face(framed, settings, no_models):
    final = run(framed, settings, "p2")
    lines = gpd.read_file(final["result"]["gpkg"], layer="candidate_lines")
    long_ = lines[lines.length_px > 300]
    assert {"face_share", "ink_id", "ink_share"} <= set(lines.columns)
    frame = long_[long_.face_share < 0.5]                  # the neat line is traced too, and lies outside the face
    assert len(frame) == 1 and frame.length_px.iloc[0] > 2500
    inside = long_[long_.face_share >= 0.5]
    assert len(inside) >= 4 and (inside.face_share > 0.9).all()
    red, black = inside[inside.color_name == "red"], inside[inside.color_name == "black"]
    assert len(red) and len(black)
    assert set(red.ink_id) & set(black.ink_id) == set()    # the red line is on another ink than the black ones
    assert (inside.ink_share > 0.5).all()

    ws = Path(final["run_dir"]) / "agent"
    sheet_json = json.loads((ws / "sheet.json").read_text())
    assert {i["ink_id"] for i in sheet_json["inks"]} >= set(inside.ink_id) and set(frame.ink_id) == {0}  # 0: outside the face
    assert sheet_json["map_face"]["method"] == "closed frame"
    head = (ws / "lines.csv").read_text().splitlines()[0].split(",")
    assert {"ink_id", "ink_share", "face_share"} <= set(head)


def test_find_lines_filters_by_ink_and_face(framed, settings, no_models):
    from lineage_trace.agent.tools import ToolBox
    final = run(framed, settings, "p3")
    tb = ToolBox(Path(final["run_dir"]) / "agent", final["image_path"], final["lines"]["json"], final["text"]["json"])
    red = [l for l in tb.lines if l["color_name"] == "red" and l["length_px"] > 300]
    ink = red[0]["ink_id"]
    rows = tb.find_lines(ink_id=str(ink), min_length_px=300).splitlines()[2:]
    assert rows and all(int(r.split(",")[5]) == ink for r in rows)
    assert {int(r.split(",")[0]) for r in rows} >= {l["line_id"] for l in red}
    assert "0 lines match" in tb.find_lines(min_face_share=1.01)


def test_prep_can_be_switched_off(sheet, settings, no_models):
    settings.prep.enabled = False
    final = run(sheet, settings, "p4")
    assert "prep" not in final and final["stage"] == "completed"
    lines = gpd.read_file(final["result"]["gpkg"], layer="candidate_lines")
    assert (lines.ink_id == 0).all() and lines.face_share.isna().all()


def test_without_a_neat_line_crossing_lines_are_taken_for_the_frame(sheet, settings, no_models):
    """A known limit of the kit's frame step, kept as it is: with no neat line, long lines that cross and close a
    loop round 20 % or more of the sheet are taken for the frame, and the face is the inside of that loop. The
    lines themselves are then outside the face, and colours are measured only inside it. This pins the behaviour
    down so that a change to it is seen."""
    final = run(sheet, settings, "p5")
    layout = json.loads(Path(final["prep"]["layout"]).read_text())
    assert layout["method"] == "closed frame" and layout["face_fraction_of_scanned"] < 0.3
    lines = gpd.read_file(final["result"]["gpkg"], layer="candidate_lines")
    assert (lines[lines.length_px > 300].face_share < 0.5).all()
