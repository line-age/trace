"""Phase 3: the run's state and county files (reference lines), the offset of the print from them (prep 07), and
the flags on_state_border / on_county_line."""
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
import shapely
from shapely.geometry import LineString, MultiLineString, Polygon

from conftest import ORIGIN
from lineage_trace import build_graph, start_input
from lineage_trace.graph import map_date_value
from lineage_trace.raster import load_map
from lineage_trace import vector


def geo(x, y):
    """pixel of the synthetic sheet -> lon, lat"""
    return ORIGIN[0] + x * ORIGIN[2], ORIGIN[1] - y * ORIGIN[2]


def line_file(path, *pixel_lines, **fields):
    gpd.GeoDataFrame(fields or dict(name=[f"l{i}" for i in range(len(pixel_lines))]),
                     geometry=[LineString([geo(*p) for p in pl]) for pl in pixel_lines], crs="EPSG:4326").to_file(path)
    return path


def test_a_lines_file_and_a_polygon_file_give_the_same_zone(sheet, tmp_path):
    """the research's border_zone took `.boundary`, which is the two end points of a line: a lines file gave a zone of
    small circles and on_state_border false almost everywhere"""
    m = load_map(sheet)
    a = Polygon([geo(100, 100), geo(450, 100), geo(450, 600), geo(100, 600)])
    b = Polygon([geo(450, 100), geo(800, 100), geo(800, 600), geo(450, 600)])
    gpd.GeoDataFrame(dict(name=["a", "b"]), geometry=[a, b], crs="EPSG:4326").to_file(tmp_path / "poly.gpkg")
    gpd.GeoDataFrame(dict(name=["a", "b"]), geometry=[LineString(a.exterior.coords), LineString(b.exterior.coords)],
                     crs="EPSG:4326").to_file(tmp_path / "lines.gpkg")
    zones = {}
    for k in ("poly", "lines"):
        lines, recs = vector.read_reference(tmp_path / f"{k}.gpkg", m.crs, vector.map_bbox(m))
        assert len(lines) == 2 and recs[0]["written"] == 2
        zones[k] = vector.border_zone(lines.geometry, 0.01, m)
    assert zones["poly"].area > 0.01                          # 0.01 degree either side of about 2.4 degrees of line
    assert zones["poly"].symmetric_difference(zones["lines"]).area < 0.01 * zones["poly"].area


def test_dated_records_are_kept_for_the_map_date(sheet, tmp_path):
    m = load_map(sheet)
    f = tmp_path / "counties.gpkg"
    gpd.GeoDataFrame(dict(ID=["k1", "k1", "k2"], START_N=[18000101, 19200101, 18000101], END_N=[19191231, 20001231, 20001231]),
                     geometry=[LineString([geo(100, 100), geo(800, 100)]), LineString([geo(100, 120), geo(800, 120)]),
                               LineString([geo(100, 500), geo(800, 500)])], crs="EPSG:4326").to_file(f)
    lines, recs = vector.read_reference(f, m.crs, vector.map_bbox(m))
    assert len(lines) == 3 and recs[0]["date_fields"] == ["START_N", "END_N"] and recs[0]["repeated_ids"] == 1
    assert "--map-date" in recs[0]["warning"]                 # two versions of k1 and no date: said, not guessed
    assert recs[0]["date_range"] == [18000101, 20001231] and recs[0]["all_valid_window"] == [19200101, 19191231]
    lines, recs = vector.read_reference(f, m.crs, vector.map_bbox(m), 19240101)
    assert sorted(lines["src_fid"]) == [2, 3] and "warning" not in recs[0]
    assert recs[0]["date"] == 19240101 and recs[0]["kept"] == 2 and recs[0]["in_map_extent"] == 3
    lines, recs = vector.read_reference(f, m.crs, vector.map_bbox(m), 17000101)     # before every record
    assert len(lines) == 0 and "2 ID values of the map extent have no record valid on 17000101" in recs[0]["warning"]
    gpd.GeoDataFrame(dict(ID=["k1", "k1"], START_N=[18000101, 19000101], END_N=[19301231, 20001231]),
                     geometry=[LineString([geo(100, 100), geo(800, 100)])] * 2, crs="EPSG:4326").to_file(f)
    lines, recs = vector.read_reference(f, m.crs, vector.map_bbox(m), 19240101)    # two versions valid at once
    assert "1 features valid on 19240101 repeat an id (ID): their dates overlap" in recs[0]["warning"]


def test_reference_texts():
    """the prompt's lines on the reference files: a column that does not exist is not named, the map date only on a
    dated file, the shift in words that agree with the summary's median dx, dy"""
    from types import SimpleNamespace
    from lineage_trace.nodes.build_prompt import reference_values
    settings = SimpleNamespace(lines=SimpleNamespace(border_buffer_deg=0.02))
    image = dict(crs="EPSG:4326", transform=[0.002, 0, -90, 0, -0.002, 40], km_per_px=0.2)
    base = dict(n_lines=24, source="prep/07_offset (shifted onto the print)", matched=True, one_direction=False,
                windows=90, shifted=True, n_flagged=7)
    states = dict(base, file="states.shp", features=23, shift_median_px=6.5, shift_dx=0.2, shift_dy=7.1)
    counties = dict(base, file="counties.gpkg", features=120, date=19190101, kept=118, shift_median_px=12.7,
                    shift_dx=-1.0, shift_dy=3.0, warnings=["2 ID values of the map extent have no record valid on 19190101"])
    v = reference_values(dict(support_files=dict(states="s.shp"), lines=dict(references=dict(states=states)),
                              image=image, map_date=19190101), settings)
    assert v["COUNTIES"] == "Not given for this run."                   # no such column: not named
    assert v["STATES"].startswith("`states.shp`: 23 features in the map extent. 7 through-lines")   # no date: undated
    assert "(matched, median shift 6.5 px: dx +0, dy +7 px)" in v["STATES"]
    assert "Lines with `on_state_border` follow a" in " ".join(v["BOUNDARY_RULE"].split())
    v = reference_values(dict(support_files=dict(counties="c.gpkg"), lines=dict(references=dict(counties=counties)),
                              image=image, map_date=19190101), settings)
    assert v["STATES"] == "Not given for this run: `on_state_border` is false for every line."
    assert "120 features in the map extent, 118 of them valid on 19190101 (the run's map date) and used." in v["COUNTIES"]
    assert "Warning: 2 ID values of the map extent have no record valid on 19190101." in v["COUNTIES"]
    assert "(matched): the flag" in v["COUNTIES"]
    assert "The shift turns across the sheet: it is 12.7 px long at the median window" in v["COUNTIES"]
    assert "dx -1, dy +3 px" in v["COUNTIES"]


def test_inputs_are_checked_at_the_start(sheet, settings, tmp_path):
    with pytest.raises(FileNotFoundError, match="counties file not found"):
        start_input(sheet, settings, run_id="r0", counties=tmp_path / "nowhere.gpkg")
    assert map_date_value("1924-01-01") == 19240101 and map_date_value(19240101) == 19240101 and map_date_value("") is None
    with pytest.raises(ValueError, match="yyyymmdd"):
        map_date_value("1924")


@pytest.fixture()
def refs(tmp_path):
    """a state border along the long black line (y 120 -> 160) and a county line along the red one (y 560 -> 420)"""
    return dict(states=line_file(tmp_path / "states.gpkg", [(60, 120), (840, 160)]),
                counties=line_file(tmp_path / "counties.gpkg", [(80, 560), (820, 420)]))


TEMPLATE = Path(__file__).resolve().parents[1] / "prompts" / "generic-prompt-graph-v2.md"


def run(sheet, settings, run_id, **kw):
    settings.agent.mode = "skip"
    settings.agent.prompt_file = TEMPLATE
    return build_graph(settings).invoke(start_input(sheet, settings, run_id=run_id, **kw),
                                        {"configurable": {"thread_id": run_id}})


def test_reference_files_flag_the_lines_and_reach_the_prompt_and_the_tools(framed, settings, no_models, refs):
    from lineage_trace.agent.tools import ToolBox
    final = run(framed, settings, "r1", **refs)
    assert final["support_files"] == {k: str(v) for k, v in refs.items()} and final["prep"]["error"] is None
    root = Path(final["run_dir"]) / "prep"
    assert (root / "01_inputs" / "support_states.gpkg").is_file() and (root / "01_inputs" / "support_counties.gpkg").is_file()
    off = json.loads((root / "07_offset" / "offset.json").read_text())
    assert {"states", "counties", "graticule"} <= set(off["references"])     # the sheet is in degrees: graticule too

    lines = json.loads(Path(final["lines"]["json"]).read_text())["lines"]
    black = max((l for l in lines if l["color_name"] == "black"), key=lambda l: abs(l["xy"][-1][0] - l["xy"][0][0]))
    red = max((l for l in lines if l["color_name"] == "red"), key=lambda l: l["length_px"])
    assert black["on_state_border"] and not black["on_county_line"]
    assert red["on_county_line"] and not red["on_state_border"]
    used = final["lines"]["references"]
    assert used["states"]["n_flagged"] >= 1 and used["counties"]["n_flagged"] >= 1
    assert used["states"]["file"] == "states.gpkg" and used["states"]["n_lines"] == 1

    ws = Path(final["prompt"]["workspace"])
    assert "on_county_line" in (ws / "lines.csv").read_text().splitlines()[0]
    tb = ToolBox(ws, final["image_path"], final["lines"]["json"], final["text"]["json"])
    assert set(tb.refs) == {"states", "counties"}
    jpg, caption = tb.view_map(overlay="support")
    assert jpg[:2] == b"\xff\xd8" and "states magenta (1 lines here" in caption and "counties blue" in caption
    table = tb.find_lines(on_county_line=True)
    assert f"\n{red['line_id']}," in table and f"\n{black['line_id']}," not in table

    from lineage_trace.nodes.identify_pipelines import prompts
    system, _ = prompts(final, settings, tb)
    assert "`on_county_line` (it follows a county line" in system and "`07_offset`, `08_type`" in system
    assert tb.has_county and "support" in tb.overlays and ",on_county_line," in table.splitlines()[1]

    task = Path(final["prompt"]["task"]).read_text()
    flat = " ".join(task.split())
    assert "## Reference lines" in task and "Lines with `on_state_border` or `on_county_line` follow a" in flat
    assert "- State borders: `states.gpkg`: 1 feature in the map extent." in flat
    section = task[task.index("## Reference lines"):task.index("## How to work")]
    assert max(len(line) for line in section.splitlines()) <= 112                              # wrapped
    assert "- County lines: `counties.gpkg`" in task and "`on_county_line`" in task
    shifted = used["states"].get("shifted")
    assert ("overlay `support` use the lines shifted onto the print" in flat) == bool(shifted)
    assert "| `07_offset` |" in task


def test_without_the_prep_the_files_are_read_by_extract_lines(sheet, settings, no_models, refs):
    settings.prep.enabled = False
    final = run(sheet, settings, "r2", **refs)
    lines = json.loads(Path(final["lines"]["json"]).read_text())["lines"]
    assert any(l["on_state_border"] for l in lines) and any(l["on_county_line"] for l in lines)
    assert final["lines"]["references"]["states"]["source"] == "the file (not shifted)"
    task = Path(final["prompt"]["task"]).read_text()
    assert "Their offset from the print was not measured" in " ".join(task.split())


def test_without_reference_files_the_run_is_the_one_before_them(sheet, settings, no_models):
    """no state or county file: no step 07, no county column, no overlay `support`, the phase 2 contract and tools"""
    from lineage_trace.agent.tools import ToolBox
    from lineage_trace.nodes.identify_pipelines import prompts
    final = run(sheet, settings, "r3")
    lines = json.loads(Path(final["lines"]["json"]).read_text())["lines"]
    assert not any(l["on_state_border"] for l in lines) and "on_county_line" not in lines[0]
    assert "references" not in final["lines"] and "07_offset" not in final["prep"]["steps"]
    run_dir = Path(final["run_dir"])
    assert not (run_dir / "prep" / "07_offset").exists() and not (run_dir / "lines" / "reference_lines.json").exists()
    assert "references" not in json.loads((run_dir / "lines" / "run.json").read_text())
    assert "on_county_line" not in gpd.read_file(run_dir / "pipelines.gpkg", layer="candidate_lines").columns
    ws = Path(final["prompt"]["workspace"])
    assert "on_county_line" not in (ws / "lines.csv").read_text().splitlines()[0]
    tb = ToolBox(ws, final["image_path"], final["lines"]["json"], final["text"]["json"])
    assert "support" not in tb.overlays and not tb.has_county and "on_county_line" not in tb.find_lines(limit=1)
    with pytest.raises(ValueError):
        tb.view_map(overlay="support")
    system, _ = prompts(final, settings, tb)
    assert "`on_state_border` (it follows a modern state\n  border or coast: usually not a pipeline),\n" in system
    assert "on_county_line" not in system and "07_offset" not in system
