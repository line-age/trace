"""Node 4 - extract_lines: trace the centre-line of all drawn linework.

Takes the ink mask of preprocess_lines and the text boxes of extract_text. Lettering is removed from the mask (inside
the boxes of the kept labels and of everything two or more OCR passes found, except long straight strokes: a line running through a label survives; then letter-shaped leftovers), the
mask is thinned to centre-lines, and the pieces are joined across junctions into through-lines: straight on, round a
bend, along a run of touching lines. The "model" is the rule-based tracer `ink_centerline`; it has no weights.

It traces ALL linework (pipelines, rivers, roads, borders, frames). Picking the pipelines is the next node's job.

Writes into lines/:
  lines.gpkg           layer `pieces`: one polyline per stretch between junctions
  through_lines.gpkg   layer `through_lines`: one polyline per drawn line as far as it could be followed
                       (line_id, length_px, length_km, color, color_name, on_state_border, on_county_line, n_pieces,
                       n_junctions, n_bends, parallel_run, max_join_px, face_share, ink_id, ink_share); layer
                       `junction_pieces`: centre-line no through-line accounts for
  through_lines.json   the same in pixel coordinates (for the agent and the result)
  reference_lines.json the run's state / county lines in pixel coordinates, as the flags used them (for the agent's
                       `view_map` overlay `support`); only when a states or counties file was given
  run.json, preview.png, preview_through_lines.png

`on_state_border` / `on_county_line`: at least 70 % of the line lies within lines.border_buffer_deg of the run's
states / counties file (start_input). The lines come from the prep: shifted onto the print where 07_offset matched
them, else as 01_inputs read them (reprojected, clipped, filtered by the map date). Without the prep the file is read
here, the same way, unshifted. Without a states file `on_state_border` is false everywhere; without a counties file
there is no `on_county_line` column, and without either no reference_lines.json and no `references` in run.json, so a
run without them gives the files it gave before they existed.

From the prep steps (preprocess_lines, prep/): `face_share`, the share of the line inside the map face (03_frame), and
`ink_id` / `ink_share`, the ink colour of 04_colours under most of the line and the share of the line it covers.
Empty (face_share, ink_share) or 0 (ink_id) when the prep did not run."""
from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import LineString

from .. import lines as ic
from .. import prep as prep_steps
from .. import vector
from ..raster import load_map
from .preprocess_lines import load_mask

PIECE_COLUMNS = dict(piece_id="int64", length_px="float64", color="object", on_state_border="bool")
LINE_COLUMNS = dict(line_id="int64", length_px="float64", length_km="float64", color="object", color_name="object",
                    on_state_border="bool", on_county_line="bool", n_pieces="int64", n_junctions="int64", n_bends="int64",
                    parallel_run="bool", max_join_px="float64", face_share="float64", ink_id="int64",
                    ink_share="float64")
JUNCTION_COLUMNS = dict(junction_piece_id="int64", length_px="float64")


def line_columns(lines: list[dict]) -> dict[str, str]:
    """LINE_COLUMNS for these lines: `on_county_line` only when the run had a counties file (the lines carry it)"""
    county = bool(lines) and "on_county_line" in lines[0]
    return {k: v for k, v in LINE_COLUMNS.items() if k != "on_county_line" or county}
REFERENCES = (("states", "on_state_border"), ("counties", "on_county_line"))


def reference_zones(state: dict, m, buffer_deg: float) -> tuple[dict, dict, dict]:
    """per reference (states, counties): the zone of the flag, the lines (map CRS) and what was used, for the files
    the run was given"""
    zones, lines, used = {}, {}, {}
    for name, _ in REFERENCES:
        path = (state.get("support_files") or {}).get(name)
        if not path:
            continue
        gpkg, found = prep_steps.reference_lines(state.get("prep"), name)
        if gpkg:
            import geopandas as gpd
            geoms = [g for g in gpd.read_file(gpkg, engine="pyogrio").to_crs(m.crs).geometry if g is not None]
            src = "prep/07_offset (shifted onto the print)" if found.get("shifted") else "prep/01_inputs (not shifted)"
        else:
            df, recs = vector.read_reference(path, m.crs, vector.map_bbox(m), state.get("map_date"))
            geoms, src = list(df.geometry), "the file (not shifted)"
            found = dict(found, layers=recs)
        zones[name] = vector.border_zone(geoms, buffer_deg, m)
        lines[name] = geoms
        layers = found.pop("layers", None) or []
        used[name] = dict(file=Path(path).name, n_lines=len(geoms), source=src, **file_totals(layers), **found)
    return zones, lines, used


def file_totals(layers: list[dict]) -> dict:
    """what step 01 read from a reference file (its layers' records): features in the map extent, and for a dated
    file read with the map date, that date, how many were kept and the warnings"""
    out = dict(features=sum(int(r.get("in_map_extent", r.get("features", 0))) for r in layers))
    if any(r.get("date") is not None for r in layers):
        out.update(date=next(r["date"] for r in layers if r.get("date") is not None),
                   kept=sum(int(r.get("kept", r.get("written", 0))) for r in layers))
    warnings = [r["warning"] for r in layers if r.get("warning")]
    return dict(out, warnings=warnings) if warnings else out


def colour_name(hex_colour: str) -> str:
    """rough colour word for the median colour under a line (HSV rules of the research's colour vocabulary).
    Thin lines mix with the paper, so treat it as a hint and look at `color` or the map when it matters."""
    rgb = np.uint8([[[int(hex_colour[i:i + 2], 16) for i in (1, 3, 5)]]])
    hh, s, v = (float(x) for x in cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[0, 0])
    hh, s = hh * 2, s / 255
    if v < 45:
        return "black"
    if s < 0.20:
        return "black" if v <= 110 else ("grey" if v <= 170 else "pale")
    if hh < 15 or hh >= 340:
        return "brown" if v <= 90 else "red"
    if hh < 40:
        return "brown" if v <= 150 else "orange"
    if hh < 65:
        return "yellow"
    if hh < 170:
        return "green"
    if hh < 260:
        return "blue"
    return "purple"


LETTERING = {"labels": (0,), "voted": (0, 1), "all": (0, 1, 2)}


MAX_BOX = 200.0          # the tracer ignores longer boxes: a long box is usually a line mis-read as text
TEXT_LINE = 1.3          # ... unless it holds this many characters per letter height of its length: a line of text


def split_text_line(q: np.ndarray, n_char: int) -> list[np.ndarray]:
    """PP-OCR boxes whole lines of text (index tables, legends, titles), which are longer than MAX_BOX and would be
    ignored, leaving their lettering to be traced. A long box that is dense with characters is cut into pieces
    shorter than MAX_BOX; a long box with few characters is left as it is (and so ignored)."""
    a, b = np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[3] - q[0])
    long_, short = max(a, b), max(min(a, b), 1.0)
    if long_ <= MAX_BOX or n_char < TEXT_LINE * long_ / short:
        return [q]
    if b > a:                                  # make q0 -> q1 the long side
        q = np.roll(q, -1, axis=0)
    n = int(np.ceil(long_ / (0.9 * MAX_BOX)))
    f = np.linspace(0, 1, n + 1)
    top, bottom = q[0] + np.outer(f, q[1] - q[0]), q[3] + np.outer(f, q[2] - q[3])
    return [np.float32([top[k], top[k + 1], bottom[k + 1], bottom[k]]) for k in range(n)]


def text_polys(boxes_file: str | Path, which: str = "voted") -> list[np.ndarray]:
    """the boxes inside which ink counts as lettering (settings: lines.lettering_boxes)"""
    with np.load(boxes_file) as z:
        keep = np.isin(z["kind"], LETTERING[which])
        out = []
        for q, n in zip(z["quads"][keep].astype(np.float32), z["nchar"][keep]):
            out += split_text_line(q, int(n))
        return out


def colours(n: int, seed: int = 3) -> list[tuple[int, int, int]]:
    rng = np.random.default_rng(seed)
    return [tuple(int(v) for v in rng.integers(0, 205, 3)) for _ in range(n)]


def draw_through(img, through, pieces, s: float, thickness: int):
    """one colour per through-line (longest drawn last), junction pieces grey"""
    for l in pieces:
        cv2.polylines(img, [(np.asarray(l.coords) * s).astype(np.int32)], False, (140, 140, 140), 1, cv2.LINE_AA)
    order = sorted(range(len(through)), key=lambda i: through[i].length)
    for i, col in zip(order, colours(len(order))):
        cv2.polylines(img, [(np.asarray(through[i].coords) * s).astype(np.int32)], False, col, thickness, cv2.LINE_AA)
    return img


def run(state: dict, settings) -> dict:
    t0 = time.time()
    m = load_map(state["image_path"])
    prep, sheet, ls = state["line_prep"], state["sheet"], settings.lines
    polys = text_polys(state["text"]["boxes"], ls.lettering_boxes)
    mask = load_mask(prep["ink_mask"])
    t = ic.trace_from_mask(m.rgb, mask, prep["scale"], prep["max_width"], polys, screens=sheet["printing_screens"])
    zones, ref_lines, refs_used = reference_zones(state, m, ls.border_buffer_deg)

    def table(lines_px, extra, keys=("on_state_border",)):
        geoms = [vector.pix2geo(l, m.transform) for l in lines_px]
        flags = {key: vector.on_border_flags(geoms, zones.get(name), m=m, lines_px=lines_px)
                 for name, key in REFERENCES if key in keys}
        recs = [dict(length_px=round(float(l.length), 1), color=c, **{k: bool(f[i]) for k, f in flags.items()}, **e)
                for i, (l, c, e) in enumerate(zip(lines_px, vector.line_colors(m, lines_px), extra))]
        return recs, geoms, flags

    pieces = ic.skeleton_polylines_cc(t["sk"], min_len=ls.min_len_px)
    precs, pgeoms, pflags = table(pieces, [dict(piece_id=i) for i in range(len(pieces))])
    pflags = pflags["on_state_border"]
    st = t["strokes"]
    through = [LineString(x["xy"]).simplify(1.0) for x in st]
    trecs, tgeoms, _ = table(through, [dict(line_id=i, n_pieces=int(x["n_arms"]), n_junctions=int(x["n_hubs"]),
                                            n_bends=int(x["n_bends"]), parallel_run=bool(x["parallel"]),
                                            max_join_px=round(float(x["max_join_px"]), 1)) for i, x in enumerate(st)],
                              keys=("on_state_border", "on_county_line") if "counties" in refs_used else ("on_state_border",))
    for r, g, a in zip(trecs, tgeoms, prep_steps.line_attributes(state.get("prep"), through)):
        r.update(length_km=round(vector.length_km(g, m.crs), 3), color_name=colour_name(r["color"]), **a)
    junction = [LineString(p + 0.5) for p in t["remnants"]]
    jrecs = [dict(junction_piece_id=i, length_px=round(float(l.length), 1)) for i, l in enumerate(junction)]
    jgeoms = [vector.pix2geo(l, m.transform) for l in junction]

    out = Path(state["run_dir"]) / "lines"
    out.mkdir(parents=True, exist_ok=True)
    vector.write_gpkg(out / "lines.gpkg", {"pieces": vector.frame(precs, pgeoms, m.crs, PIECE_COLUMNS)}, {"pieces": "LineString"})
    vector.write_gpkg(out / "through_lines.gpkg",
                      {"through_lines": vector.frame(trecs, tgeoms, m.crs, line_columns(trecs)),
                       "junction_pieces": vector.frame(jrecs, jgeoms, m.crs, JUNCTION_COLUMNS)},
                      {"through_lines": "LineString", "junction_pieces": "LineString"})
    (out / "through_lines.json").write_text(json.dumps(dict(
        lines=[dict(r, xy=np.asarray(l.coords).round(1).tolist()) for r, l in zip(trecs, through)],
        junction_pieces=[dict(r, xy=np.asarray(l.coords).round(1).tolist()) for r, l in zip(jrecs, junction)])))
    ref_file = out / "reference_lines.json"
    ref_file.unlink(missing_ok=True)
    for name, key in REFERENCES:
        if name in refs_used:
            refs_used[name]["n_flagged"] = int(sum(r[key] for r in trecs))
    if refs_used:
        def parts(g):
            h = vector.geo2pix(g, m.transform)
            return getattr(h, "geoms", [h])
        px = {name: dict(refs_used[name], lines=[np.asarray(q.coords).round(1).tolist() for g in ref_lines[name]
                                                 for q in parts(g)]) for name in refs_used}
        ref_file.write_text(json.dumps(px))
    if settings.output.previews:
        img, s = vector.preview_base(m)
        vector.save_preview(out / "preview.png", vector.draw_lines(img, pieces, s))
        img, s = vector.preview_base(m)
        vector.save_preview(out / "preview_through_lines.png", draw_through(img, through, [], s, 1))
    info = dict(model="ink_centerline", map=m.path.name, printing_screens=bool(sheet["printing_screens"]),
                line_width_px=float(prep["scale"]), text_boxes=len(polys), lettering_boxes=ls.lettering_boxes, min_len_px=ls.min_len_px,
                n_lines=len(pieces), n_on_state_border=int(np.sum(pflags)), n_through_lines=len(through),
                **(dict(references=refs_used) if refs_used else {}),
                n_junction_pieces=len(junction), n_bend_joins=int(sum(x["n_bends"] for x in st)),
                n_through_parallel_runs=int(sum(x["parallel"] for x in st)),
                total_length_px=round(float(sum(l.length for l in pieces))), seconds=round(time.time() - t0, 1))
    (out / "run.json").write_text(json.dumps(info, indent=2))
    return dict(lines=dict(pieces_gpkg=str(out / "lines.gpkg"), gpkg=str(out / "through_lines.gpkg"),
                           json=str(out / "through_lines.json"), n_pieces=len(pieces), n_through_lines=len(through),
                           n_junction_pieces=len(junction), n_bend_joins=info["n_bend_joins"],
                           n_through_parallel_runs=info["n_through_parallel_runs"], text_boxes=len(polys),
                           **(dict(references=refs_used, reference_lines=str(ref_file)) if refs_used else {})))
