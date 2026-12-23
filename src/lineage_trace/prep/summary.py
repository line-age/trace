"""Step 09: a one-page text summary of steps 01-08, for the model's prompt (prompt kit v2h5, `tools/prep/summary.py`).

Collects what a model needs first, in plain text, so that it doesn't have to open the JSON files
one by one: inputs, frame, colours with their roles and scales, map type per line ink, offsets,
and the tile grid. Long details stay in the step folders; the summary says where.

Two things are added here rather than copied:
- Offset coverage: the map face is split into 3 x 3 cells, and for each matched reference the
  number of accepted windows per cell and the fitted shift at the cell centre are listed. A cell
  with fewer than `min_cell_windows` windows has a shift that comes from the fit elsewhere
  (extrapolated); it is marked so the model checks it before relying on it.
- Tile map: each tile is marked by what it holds: '#' map face with ink, '.' map face with little
  ink (less than a fifth of the median tile's ink share), 'm' mostly outside the map face (margin,
  frame, warp fill). Tiles marked 'm' or '.' can usually be skipped.

Writes 09_summary/: summary.md, step.json.

Changed from the kit: run by the `build_prompt` node (`run(ctx)`) instead of from the command line; the offsets
section says why nothing was measured: no state or county file (07 then does not run, and the summary is the one
of a run before these files existed), 07 failed (it runs last, so a failure leaves the rest), or no reference; the
tiles are windows to look at (no tile images are written); the map type line names no
script option, since the model has no scripts; the last known limit points to the tracer's lines.
"""
from __future__ import annotations

import csv
import datetime
from pathlib import Path

import numpy as np

from . import common as C


def fmt(v, n=0):
    return "-" if v is None else f"{v:.{n}f}"


def field_shift(f: dict, W: int, H: int):
    """the shift (dx, dy px) of 07's fitted field `f` at a pixel (col, row)"""
    deg, cx, cy = f["degree"], np.array(f["coef_x"]), np.array(f["coef_y"])

    def shift(col, row):
        x, y = (col - W / 2) / (W / 2), (row - H / 2) / (H / 2)
        b = [1.0] + ([x, y] if deg >= 1 else []) + ([x * x, x * y, y * y] if deg >= 2 else [])
        return float(np.dot(b, cx[:len(b)])), float(np.dot(b, cy[:len(b)]))
    return shift


def window_shift_medians(root, name: str) -> tuple[float, float] | None:
    """median dx, dy (px) of 07's field at the windows of reference `name`: the "Shift at the windows" of the
    summary; None without a field"""
    root = Path(root)
    off_file = root / "07_offset" / "offset.json"
    if not off_file.exists():
        return None
    f = (C.read_json(off_file)["references"].get(name) or {}).get("field")
    if not f:
        return None
    m = C.read_json(root / "01_inputs" / "inputs.json")["map"]
    shift = field_shift(f, m["width"], m["height"])
    sh = np.array([shift(float(w["col"]), float(w["row"])) for w in csv.DictReader(open(root / "07_offset" / "windows.csv"))
                   if w["reference"] == name])
    return (float(np.median(sh[:, 0])), float(np.median(sh[:, 1]))) if len(sh) else None


def run(ctx):
    step = C.Step(ctx, "09_summary")
    d = {s: C.step_dir(ctx, s) for s in C.STEPS}
    inp = C.read_json(C.need(d["01_inputs"] / "inputs.json", "inspect_inputs.py"))
    lay = C.read_json(C.need(d["03_frame"] / "layout.json", "frame.py"))
    clus = {c["id"]: c for c in C.read_json(C.need(d["04_colours"] / "clusters.json", "colours.py"))["colours"]}
    prof = {p["id"]: p for p in C.read_json(C.need(d["05_scales"] / "profile.json", "scales.py"))["colours"]}
    off_file = d["07_offset"] / "offset.json"
    off = C.read_json(off_file) if off_file.exists() else None
    mt = C.read_json(C.need(d["08_type"] / "map_type.json", "map_type.py"))
    min_cell = step.param("min_cell_windows", 5, "R", "fewer accepted windows in a cell: its shift is extrapolated")
    blank_rel = step.param("blank_tile_rel", 0.2, "R", "a tile with less than this share of the median tile's ink is nearly blank")
    margin_face = step.param("margin_face_share", 0.25, "R", "a tile with less map face than this is margin")

    m = inp["map"]
    W, H = m["width"], m["height"]
    L = [f"# Prep summary: {ctx.label}", "",
         f"Made {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')} from the prep outputs in "
         f"`prep/`. Pixel coordinates of the GeoTIFF (x = column, y = row, boxes "
         f"[x0, y0, x1, y1]); shifts are printed - reference, +x east, +y south.", ""]

    # inputs
    e = m["extent"]
    L += ["## Inputs", "",
          f"- Map: {W} x {H} px, {m.get('crs_name')} (EPSG {m.get('epsg')}), pixel "
          f"{abs(m['pixel_size'][0]):.5g} x {abs(m['pixel_size'][1]):.5g}; extent x {e['xmin']:.3f} to "
          f"{e['xmax']:.3f}, y {e['ymin']:.3f} to {e['ymax']:.3f}; warp fill {m['warp_fill_fraction']:.0%} of the scan."]
    for name, s in (inp.get("support") or {}).items():
        for ly in s.get("layers", []):
            dates = ""
            if ly.get("date_fields"):
                dates = (f"; dated ({', '.join(ly['date_fields'])}): records from {ly['date_range'][0]} to "
                         f"{ly['date_range'][1]}, all valid together from {ly['all_valid_window'][0]} to "
                         f"{ly['all_valid_window'][1]}")
                if ly.get("date") is not None:
                    dates += f"; kept {ly['kept']} valid on {ly['date']} (the run's map date)"
            L.append(f"- Support `{name}`: {ly['geometry']}, {ly.get('in_map_extent', ly.get('features'))} "
                     f"features in the map extent{dates}. In the map CRS, clipped: `01_inputs/support_{name}.gpkg`.")
            if ly.get("warning"):
                L.append(f"  - Warning: {ly['warning']}.")
    L.append("")

    # frame
    fb = lay["face_bbox"]
    L += ["## Frame and map face", "",
          f"- {lay['method']}; face box {fb}, {lay['face_fraction_of_scanned']:.0%} of the scanned area; frame band "
          f"{lay.get('frame_band_px')} px; gaps closed up to {lay.get('gap_closed_px')} px.",
          "- Panels (legend, title, index) are not detected: find them on the overview.", ""]

    # colours
    roles = {r["id"]: r for r in mt["colours"]}
    L += ["## Ink colours", "",
          "Numbered by size. Role, from measured traits (08): line, light (light ink or blend at stroke edges), "
          "area (screen, stipple, text), edge (rim of a darker colour), speckle, not ink. A colour is not a "
          "symbol: one ink can serve several symbols. Samples: `04_colours/colour_<id>_sample.jpg`.", "",
          "| id | colour | L a b | share of ink | role | stroke widths px | text height px | dash pairs (length, gap px) | touches most | line length (map heights) |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for k, c in clus.items():
        p, r = prof[k], roles.get(k, {})
        lab = " ".join(f"{v:.0f}" for v in c["lab_median"])
        tch = max(c["touches"].items(), key=lambda t: t[1]) if c.get("touches") else None
        dash = str(p["dash_pairs"])
        if p.get("dash_length_modes"):
            dash += f" ({p['dash_length_modes']}, {p['dash_gap_modes']})"
        L.append(f"| {k} | {c['rgb_hex']} | {lab} | {c['share_of_ink']:.1%} | {r.get('role', '-')} | "
                 f"{p['width_modes']} | {p['text_height_modes'] or '-'} | {dash} | "
                 f"{f'{tch[0]} ({tch[1]:.0%})' if tch else '-'} | {fmt(r.get('line_heights'), 1)} |")
    L += ["", "Role reasons:"] + [f"- {r['id']}: {r['role']}: {r['role_why']}" for r in mt["colours"]] + [""]

    # map type
    L += ["## Map type (08)", "",
          f"- Line inks: {mt['line_inks']}. Line length is the centre line of the ink's long strokes, in units of "
          f"the face's short side ({mt['face_short_side_px']} px).",
          f"- Type if one ink alone were the target: "
          + ", ".join(f"{k}: {v}" for k, v in mt["if_target_alone"].items()) + ".",
          f"- Decided now: {mt['type'] or 'no'} ({mt['why']})."
          if mt["type"] else "- Not decided: needs the target colours from the legend.", ""]

    # offsets
    L += ["## Offsets (07)", ""]
    if off is None and not inp.get("support"):
        L += ["- Not measured: no state or county file was given for this run.", ""]
    elif off is None:
        L += ["- Not measured: step 07 failed (see `log.md`).", ""]
    elif not off["references"]:
        L += [f"- Not measured: {off.get('note', 'no reference')}.", ""]
    else:
        L += [f"Search radius {off['search_px']} px, window length {off['window_px']} px. Montage and vectors per "
              f"reference: `07_offset/montage_<ref>.jpg`, `vectors_<ref>.jpg`; windows in `07_offset/windows.csv`.", ""]
        rows = list(csv.DictReader(open(d["07_offset"] / "windows.csv")))
        x0, y0, x1, y1 = fb
        for name, r in off["references"].items():
            f = r.get("field")
            if not f:
                L.append(f"- `{name}`: no field ({r.get('note', 'too few windows')}).")
                continue
            deg = f["degree"]
            err = f["heldout_median_abs_err_px"][str(deg)]
            head = (f"- `{name}`: {'MATCHED' if r['matched'] else 'NOT matched'} on {r['ink']}; degree {deg}, held-out "
                    f"error {err:.1f} px (match needs <= {2 * r['peak_width_px']:.0f}), {r['windows_accepted']} windows, "
                    f"one direction only: {r['one_direction']}.")
            if not r["matched"]:
                L.append(head + " Not a measurement: the map may not print it, or it fits no smooth field.")
                continue
            shift = field_shift(f, W, H)
            wr = [(float(w["col"]), float(w["row"])) for w in rows if w["reference"] == name]
            sh = np.array([shift(*w) for w in wr]) if wr else np.zeros((0, 2))
            if len(sh):
                head += f" Shift at the windows: median dx {np.median(sh[:, 0]):+.0f}, dy {np.median(sh[:, 1]):+.0f} px."
            L.append(head)
            L.append("  3 x 3 cells of the face (windows; shift dx, dy at the cell centre; * = fewer than "
                     f"{min_cell} windows, extrapolated):")
            for j in range(3):
                cells = []
                for i in range(3):
                    cxl, cxr = x0 + (x1 - x0) * i / 3, x0 + (x1 - x0) * (i + 1) / 3
                    cyt, cyb = y0 + (y1 - y0) * j / 3, y0 + (y1 - y0) * (j + 1) / 3
                    n = sum(1 for (a, b) in wr if cxl <= a < cxr and cyt <= b < cyb)
                    sx, sy = shift((cxl + cxr) / 2, (cyt + cyb) / 2)
                    cells.append(f"{n:4d}: {sx:+4.0f},{sy:+4.0f}{'*' if n < min_cell else ' '}")
                L.append("  " + " | ".join(cells))
        L.append("")

    # tiles
    tiles = [t for t in csv.DictReader(open(d["06_tiles"] / "crops.csv")) if t["purpose"] == "tile"]
    face = C.load_mask(d["03_frame"] / "face.npz")
    ink = C.load_mask(d["02_ink"] / "ink.npz") & face
    info = {}
    for t in tiles:
        a, b, c2, d2 = (int(t[k]) for k in ("col0", "row0", "col1", "row1"))
        fs = face[b:d2, a:c2].mean()
        info[t["name"]] = (fs, ink[b:d2, a:c2].sum() / max(1, face[b:d2, a:c2].sum()))
    med = np.median([v[1] for v in info.values() if v[0] >= margin_face] or [0])
    rr = sorted({n.split("_")[0] for n in info})
    cc = sorted({n.split("_")[1] for n in info})
    L += ["## Tiles (06)", "",
          f"{len(tiles)} tiles of 1024 px with 128 px overlap, named rNN_cNN: windows (col0, row0, col1, row1) in "
          f"`06_tiles/crops.csv`, grid on `06_tiles/overview_grid.jpg`. '#' map face with ink, '.' map face with "
          f"little ink, 'm' mostly margin, ' ' no tile (warp fill).", "", "```",
          "     " + "".join(f"{c:>4}" for c in cc)]
    for r_ in rr:
        s = []
        for c_ in cc:
            v = info.get(f"{r_}_{c_}")
            s.append(" " if v is None else ("m" if v[0] < margin_face else ("." if v[1] < blank_rel * med else "#")))
        L.append(f"  {r_}" + "".join(f"{x:>4}" for x in s))
    L += ["```", ""]

    L += ["## Known limits", "",
          "- The ink mask holds tints and speckle as well as lines; colour roles say which is which.",
          "- Dash detection is weak (dash-dot patterns are missed)."]
    if off is not None:
        L.append("- An unmatched offset reference was not measured; cells marked * are extrapolated.")
    L.append("- The prep traces no lines: the traced lines are the tracer's (`lines.csv`).")
    text = "\n".join(L) + "\n"
    (step.dir / "summary.md").write_text(text)
    step.result("characters", len(text))
    step.finish()
    return step.dir / "summary.md"
