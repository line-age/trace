"""The folder the agent works in (`<run>/agent/`).

  sheet.json            facts about the sheet and what was extracted (size, scale, counts, line colours; the inks
                        and the map face measured by the prep steps)
  lines.csv             every through-line: id, length, colour, flags, bounding box and end points in pixels
  junction_pieces.csv   centre-line pieces inside junctions that no through-line accounts for
  text.csv              every label that was read: id, text, kind, confidence, position in pixels and lon / lat
  map_overview.jpg      the whole sheet, scaled down
  lines_overview.jpg    the same with the through-lines drawn on it
  inputs/               the caller's extra files, as they were given
  decisions.json        what the agent has decided so far (written by its tools)
  transcript.jsonl      what the agent did

Coordinates everywhere are pixels of the input image: x to the right, y down."""
from __future__ import annotations

import csv
import json
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from .. import prep
from ..raster import load_map

LINE_FIELDS = ["line_id", "length_px", "length_km", "color", "color_name", "ink_id", "ink_share", "face_share",
               "on_state_border", "on_county_line", "n_pieces", "n_junctions",
               "n_bends", "parallel_run", "max_join_px", "x_min", "y_min", "x_max", "y_max", "x_start", "y_start",
               "x_end", "y_end"]
TEXT_FIELDS = ["text_id", "text", "kind", "conf", "votes", "ocr_text", "angle_deg", "height_px", "x", "y", "lon", "lat"]


def _bbox(xy) -> dict:
    a = np.asarray(xy, np.float32)
    return dict(x_min=round(float(a[:, 0].min())), y_min=round(float(a[:, 1].min())), x_max=round(float(a[:, 0].max())),
                y_max=round(float(a[:, 1].max())), x_start=round(float(a[0, 0])), y_start=round(float(a[0, 1])),
                x_end=round(float(a[-1, 0])), y_end=round(float(a[-1, 1])))


def _face(p: dict | None) -> dict | None:
    """the map face of 03_frame, as the agent needs it: how it was found and its box"""
    if not (p or {}).get("layout"):
        return None
    lay = json.loads(Path(p["layout"]).read_text())
    return dict(method=lay.get("method"), box_px=lay.get("face_bbox"), frame_band_px=lay.get("frame_band_px"),
                share_of_scanned_area=round(lay.get("face_fraction_of_scanned", 0), 3))


def build(state: dict, settings) -> Path:
    ws = Path(state["run_dir"]) / "agent"
    (ws / "inputs").mkdir(parents=True, exist_ok=True)
    data = json.loads(Path(state["lines"]["json"]).read_text())
    text = json.loads(Path(state["text"]["json"]).read_text())

    with open(ws / "lines.csv", "w", newline="") as f:
        county = bool(data["lines"]) and "on_county_line" in data["lines"][0]       # only with a counties file
        w = csv.DictWriter(f, fieldnames=[k for k in LINE_FIELDS if k != "on_county_line" or county], extrasaction="ignore")
        w.writeheader()
        for l in data["lines"]:
            w.writerow(dict(l, **_bbox(l["xy"])))
    with open(ws / "junction_pieces.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["junction_piece_id", "length_px", "x_min", "y_min", "x_max", "y_max"], extrasaction="ignore")
        w.writeheader()
        for l in data["junction_pieces"]:
            w.writerow(dict(l, **_bbox(l["xy"])))
    with open(ws / "text.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=TEXT_FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(text)

    km = Counter()
    n = Counter()
    for l in data["lines"]:
        km[l["color_name"]] += l["length_km"]
        n[l["color_name"]] += 1
    sheet = dict(image=state["image"], sheet=state["sheet"],
                 extracted=dict(through_lines=len(data["lines"]), junction_pieces=len(data["junction_pieces"]),
                                labels=len(text), labels_by_kind=state["text"].get("by_kind", {})),
                 lines_by_colour={c: dict(n=n[c], km=round(km[c], 1)) for c in sorted(n, key=lambda c: -km[c])},
                 inks=prep.ink_table(state.get("prep")), map_face=_face(state.get("prep")))
    (ws / "sheet.json").write_text(json.dumps(sheet, indent=1))

    m = load_map(state["image_path"])
    h, w_ = m.shape
    s = min(1.0, 2000 / max(h, w_))
    small = cv2.resize(m.rgb, (int(w_ * s), int(h * s)), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(ws / "map_overview.jpg"), cv2.cvtColor(small, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
    faded = (small.astype(np.float32) * 0.45 + 255 * 0.55).astype(np.uint8)
    for l in data["lines"]:
        cv2.polylines(faded, [(np.asarray(l["xy"]) * s).astype(np.int32)], False, (200, 30, 40), 1, cv2.LINE_AA)
    cv2.imwrite(str(ws / "lines_overview.jpg"), cv2.cvtColor(faded, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])

    ref = (state.get("lines") or {}).get("reference_lines")
    (ws / "reference_lines.json").unlink(missing_ok=True)
    if ref and Path(ref).is_file():                 # the state / county lines, for view_map's overlay `support`
        shutil.copyfile(ref, ws / "reference_lines.json")

    copied = []
    for src in state.get("extra_files") or []:
        src = Path(src)
        if not src.is_file():
            raise FileNotFoundError(f"extra file for the agent not found: {src}")
        shutil.copyfile(src, ws / "inputs" / src.name)
        copied.append(f"inputs/{src.name}")
    (ws / "inputs" / "FILES.txt").write_text("\n".join(copied) + ("\n" if copied else ""))
    return ws
