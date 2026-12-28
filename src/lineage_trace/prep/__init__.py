"""Measurements of the sheet before the agent reads it: the preparation steps of the prompt kit (v2h5,
`tools/prep/`), ported to run inside `preprocess_lines`.

  01_inputs   size, CRS, warp fill; state / county files        inputs.py
  02_ink      paper colour, ink above the paper's own noise     ink.py
  03_frame    neat line and map face                            frame.py
  04_colours  ink colours (clusters in Lab), colour per pixel   colours.py
  05_scales   stroke width, text height, dashes per colour      scales.py
  06_tiles    tile grid and overviews (no tile images)          tiles.py
  08_type     role of each colour, line length per line ink     map_type.py
  07_offset   offset of the printed lines from the state / county  offset.py
              files and the 1-degree graticule, matched or not

07 runs only when the run has a state or county file, so a run without them is the run it was before they existed
(the kit also ran it on the graticule alone). It runs last (the kit ran it before 08): the steps stop at the first
failure, and 08 does not need 07, so a failure in 07 costs only the offsets. 09_summary is written by the build_prompt node (`summary.py`).

Outputs: `<run>/prep/<NN_step>/` with the kit's folder and file names, `step.json` per step, `log.md`. So a run's
prep can be compared folder by folder with the kit's `run_prep.sh` output for the same map.

What the rest of the graph uses: per through-line `face_share` and `ink_id` / `ink_share` (`line_attributes`), the
table of inks in the agent's `sheet.json` (`ink_table`), and the reference lines, shifted onto the print where 07
matched them (`reference_lines`), for `on_state_border` and `on_county_line`."""
from __future__ import annotations

import time
import traceback
from pathlib import Path

import numpy as np

from . import colours, frame, ink, inputs, map_type, offset, scales, summary, tiles
from .common import Ctx, load_mask, read_json, step_dir

STEPS = [("01_inputs", inputs.run), ("02_ink", ink.run), ("03_frame", frame.run), ("04_colours", colours.run),
         ("05_scales", scales.run), ("06_tiles", tiles.run), ("08_type", map_type.run), ("07_offset", offset.run)]


def steps_for(ctx: Ctx) -> list:
    """the steps this run makes: 07_offset only with a state or county file"""
    return [(n, f) for n, f in STEPS if n != "07_offset" or any((ctx.support or {}).values())]


def run_all(ctx: Ctx, on_step=lambda done, total, name: None) -> dict:
    """run the steps in order. A step that fails stops the rest: its error is returned (and logged), not raised,
    so the workflow goes on without the measurements that are missing (every later use of them is optional)."""
    done, seconds, error = [], {}, None
    steps = steps_for(ctx)
    for i, (name, fn) in enumerate(steps):
        on_step(i, len(steps), name)
        t0 = time.time()
        try:
            fn(ctx)
        except Exception as e:                 # noqa: BLE001 - reported in the state, the run continues
            error = dict(step=name, error=f"{type(e).__name__}: {e}")
            with open(Path(ctx.root) / "log.md", "a") as f:
                f.write(f"- [{name}] FAILED: {error['error']}\n\n```\n{traceback.format_exc()}```\n")
            break
        seconds[name] = round(time.time() - t0, 1)
        done.append(name)
    on_step(len(done), len(steps), "done")
    return dict(dir=str(ctx.root), steps=done, seconds=seconds, error=error, **outputs(ctx.root, done))


def outputs(root, done) -> dict:
    """paths of the files later nodes read, for the steps that finished"""
    root = Path(root)
    files = dict(fill=("01_inputs", "fill.npz"), inputs=("01_inputs", "inputs.json"), ink=("02_ink", "ink.npz"),
                 face=("03_frame", "face.npz"), layout=("03_frame", "layout.json"), labels=("04_colours", "labels.npy"),
                 clusters=("04_colours", "clusters.json"), palette=("04_colours", "palette.png"),
                 profile=("05_scales", "profile.json"), crops=("06_tiles", "crops.csv"),
                 map_type=("08_type", "map_type.json"), offset=("07_offset", "offset.json"))
    return {k: str(root / s / f) for k, (s, f) in files.items() if s in done and (root / s / f).exists()}


def line_attributes(prep: dict | None, lines_px, step_px: float = 2.0) -> list[dict]:
    """per line (pixel LineStrings): share of the line inside the map face (03), and the ink colour (04) under most
    of it with the share of the line it covers. Sampled every `step_px` along the line; a sample on a pixel that 04
    left unlabelled (not ink, or the anti-aliased rim) takes a labelled neighbour's colour. Lines get None / 0 where
    the step did not run."""
    from scipy import ndimage as ndi
    prep = prep or {}
    face = load_mask(prep["face"]) if prep.get("face") else None
    labels = np.load(prep["labels"]) if prep.get("labels") else None
    if labels is not None:
        labels = np.where(labels > 0, labels, ndi.grey_dilation(labels, size=(3, 3)))
    out = []
    for g in lines_px:
        rec = dict(face_share=None, ink_id=0, ink_share=None)
        xy = np.asarray(g.segmentize(step_px).coords) if g.length > 0 else np.asarray(g.coords)
        ref = face if face is not None else labels
        if ref is not None and len(xy):
            c = np.clip(np.round(xy[:, 0]).astype(int), 0, ref.shape[1] - 1)
            r = np.clip(np.round(xy[:, 1]).astype(int), 0, ref.shape[0] - 1)
            if face is not None:
                rec["face_share"] = round(float(face[r, c].mean()), 3)
            if labels is not None:
                ids = labels[r, c]
                k = np.bincount(ids[ids > 0]) if (ids > 0).any() else np.zeros(1, int)
                if k.max() > 0:
                    rec["ink_id"] = int(np.argmax(k))
                    rec["ink_share"] = round(float(k.max() / len(ids)), 3)
                else:
                    rec["ink_share"] = 0.0
        out.append(rec)
    return out


def ink_table(prep: dict | None) -> list[dict]:
    """the inks of 04 with what 05 and 08 measured about each, for the agent's sheet.json"""
    prep = prep or {}
    if not prep.get("clusters"):
        return []
    prof = {p["id"]: p for p in read_json(prep["profile"])["colours"]} if prep.get("profile") else {}
    roles = {r["id"]: r for r in read_json(prep["map_type"])["colours"]} if prep.get("map_type") else {}
    rows = []
    for c in read_json(prep["clusters"])["colours"]:
        p, r = prof.get(c["id"], {}), roles.get(c["id"], {})
        rows.append(dict(ink_id=c["id"], rgb_hex=c["rgb_hex"], lab=[round(v, 1) for v in c["lab_median"]],
                         share_of_ink=round(c["share_of_ink"], 4), role=r.get("role"), role_why=r.get("role_why"),
                         stroke_width_modes_px=p.get("width_modes"), text_height_modes_px=p.get("text_height_modes"),
                         dash_pairs=p.get("dash_pairs"), dash_length_modes_px=p.get("dash_length_modes"),
                         dash_gap_modes_px=p.get("dash_gap_modes"),
                         line_length_map_heights=None if r.get("line_heights") is None else round(r["line_heights"], 2)))
    return rows


def reference_lines(prep: dict | None, name: str) -> tuple[str | None, dict]:
    """the prep's copy of one reference file (`states`, `counties`): the lines shifted onto the print when 07 matched
    them (`07_offset/<name>_shifted.gpkg`), else the lines of 01 (reprojected, clipped, filtered by date). Returns
    (GeoPackage or None, what 01 read (`layers`: its records in inputs.json) and what 07 found: matched,
    shift_median_px (the median length of the shift at the windows), shift_dx / shift_dy (the median of each part, as
    the summary prints them), one_direction, windows)."""
    prep = prep or {}
    root = Path(prep["dir"]) if prep.get("dir") else None
    if root is None or "01_inputs" not in (prep.get("steps") or []):
        return None, {}
    found = {}
    inp = root / "01_inputs" / "inputs.json"
    if inp.exists():
        found["layers"] = (read_json(inp).get("support", {}).get(name) or {}).get("layers", [])
    if prep.get("offset"):
        r = read_json(prep["offset"])["references"].get(name) or {}
        if r.get("field"):
            dxy = summary.window_shift_medians(root, name)
            found.update(matched=bool(r["matched"]), shift_median_px=round(r["shift_at_windows_px"]["median"], 1),
                         one_direction=bool(r["one_direction"]), windows=r["windows_accepted"],
                         **(dict(shift_dx=round(dxy[0], 1), shift_dy=round(dxy[1], 1)) if dxy else {}))
        elif r:
            found.update(matched=False, windows=r.get("windows_accepted", 0), note=r.get("note"))
    shifted, plain = root / "07_offset" / f"{name}_shifted.gpkg", root / "01_inputs" / f"support_{name}.gpkg"
    if found.get("matched") and shifted.exists():
        return str(shifted), dict(found, shifted=True)
    return (str(plain) if plain.exists() else None), dict(found, shifted=False)


__all__ = ["Ctx", "STEPS", "steps_for", "run_all", "outputs", "line_attributes", "ink_table", "reference_lines", "step_dir"]
