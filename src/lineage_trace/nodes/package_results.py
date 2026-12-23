"""Node 6 - package_results: the result as one GeoPackage.

Reads the decision file, checks it (unknown ids dropped, a line claimed twice kept once; every problem becomes a
warning in the state), builds one feature per pipeline from the tracer's geometry, and writes `pipelines.gpkg`:

  pipelines         MultiLineString, one feature per pipeline: pipeline_id, commodity, status, operator, label,
                    confidence, evidence, attributes (JSON), length_km, n_lines, n_parts, max_bridge_px,
                    source_line_ids (JSON), map_id
  uncertain         MultiLineString, one feature per uncertain entry of the agent (lines it left out or doubted, for a
                    person to review): uncertain_id, reason, label, length_km, n_lines, n_parts, source_line_ids, map_id
  text              Polygon, one per label read on the map: text, kind, conf, votes, ocr_text, angle_deg, height_px, lon, lat
  candidate_lines   LineString, every traced through-line with its attributes, the pipeline it went to and the uncertain
                    entry it is in (if any)
  junction_pieces   LineString, centre-line inside junctions that no through-line accounts for

All layers are in the CRS of the input image. The last two are for review (output.include_candidates).

Joining: the lines of one pipeline are chained end to end. Ends closer than agent.join_max_gap_px are connected with
a straight piece (`max_bridge_px` records the longest). At a T junction the end of the branch is taken to the
nearest point of the other line and the two stay separate parts. Lines further apart stay separate parts too."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import LineString, MultiLineString, Point, Polygon

from .. import vector
from ..agent import decisions as D
from ..raster import load_map
from .extract_lines import JUNCTION_COLUMNS, line_columns
from .extract_text import COLUMNS as TEXT_COLUMNS

PIPELINE_COLUMNS = dict(pipeline_id="object", commodity="object", status="object", operator="object", label="object",
                        confidence="float64", evidence="object", attributes="object", length_km="float64",
                        n_lines="int64", n_parts="int64", max_bridge_px="float64", source_line_ids="object",
                        map_id="object")
UNCERTAIN_COLUMNS = dict(uncertain_id="object", reason="object", label="object", length_km="float64", n_lines="int64",
                         n_parts="int64", source_line_ids="object", map_id="object")


def join(paths: list[np.ndarray], max_gap: float, touch: float = 3.0) -> tuple[list[np.ndarray], float]:
    """chain polylines end to end, nearest ends first, while the gap between the ends is at most max_gap.
    At a T junction, where the end of one line meets the other somewhere along its run, the end is extended to the
    nearest point of the other line (if it does not touch it already) and the two stay separate parts of the
    feature. Returns (chains, longest gap bridged)."""
    chains = [np.asarray(p, np.float64) for p in paths if len(p) >= 2]
    ids = list(range(len(chains)))                 # identity of each chain, so that pairs can be remembered
    fresh, touching, bridged = len(chains), set(), 0.0
    while len(chains) > 1:
        n = len(chains)
        ends = np.array([[c[0], c[-1]] for c in chains])                                  # n x 2 x 2
        d = np.linalg.norm(ends[:, None, :, None, :] - ends[None, :, None, :, :], axis=-1)     # n x n x 2 x 2
        skip = np.tril(np.ones((n, n), bool))
        for i in range(n):
            for j in range(i + 1, n):
                if (ids[i], ids[j]) in touching:
                    skip[i, j] = True
        d[skip] = np.inf
        i, j, ei, ej = (int(v) for v in np.unravel_index(np.argmin(d), d.shape))
        gap = float(d[i, j, ei, ej])
        if gap > max_gap:
            break
        if gap > touch:                    # T junction? an end much nearer to the other line's run than to its end
            side = [(LineString(chains[b]).distance(Point(ends[a, e])), a, e, b) for a, e, b in ((i, ei, j), (j, ej, i))]
            off, a, e, b = min(side)
            if off < 0.5 * gap:
                if off > 0.5:              # reach the other line at its nearest point instead of at its end
                    q = LineString(chains[b]).interpolate(LineString(chains[b]).project(Point(ends[a, e])))
                    chains[a] = np.vstack([chains[a], [[q.x, q.y]]]) if e == 1 else np.vstack([[[q.x, q.y]], chains[a]])
                    bridged = max(bridged, float(off))
                touching.add((ids[i], ids[j]))
                continue
        a = chains[i] if ei == 1 else chains[i][::-1]                       # a ends at the joint
        b = chains[j] if ej == 0 else chains[j][::-1]                       # b starts at the joint
        chains[i] = np.vstack([a, b[1:] if gap < 0.5 else b])
        ids[i], fresh = fresh, fresh + 1
        del chains[j], ids[j]
        bridged = max(bridged, gap)
    return chains, bridged


def run(state: dict, settings) -> dict:
    m = load_map(state["image_path"])
    data = json.loads(Path(state["lines"]["json"]).read_text())
    lines, junction = data["lines"], data["junction_pieces"]
    text = json.loads(Path(state["text"]["json"]).read_text())
    df = Path(state["agent"]["decisions"])
    dec, problems = D.validate(json.loads(df.read_text()) if df.exists() else D.empty(), len(lines), len(junction))

    recs, geoms, owner, jowner = [], [], {}, {}
    for p in dec["pipelines"]:
        paths = [np.asarray(lines[i]["xy"]) for i in p["line_ids"]] + [np.asarray(junction[i]["xy"]) for i in p["junction_piece_ids"]]
        chains, bridged = join(paths, settings.agent.join_max_gap_px)
        g = vector.pix2geo(MultiLineString([LineString(c) for c in chains]), m.transform)
        recs.append(dict(pipeline_id=p["pipeline_id"], commodity=p["commodity"], status=p["status"], operator=p["operator"],
                         label=p["label"], confidence=p["confidence"], evidence=p["evidence"],
                         attributes=json.dumps(p["attributes"]), length_km=round(vector.length_km(g, m.crs), 3),
                         n_lines=len(p["line_ids"]), n_parts=len(chains), max_bridge_px=round(bridged, 1),
                         source_line_ids=json.dumps(p["line_ids"]), map_id=m.id))
        geoms.append(g)
        owner.update({i: p["pipeline_id"] for i in p["line_ids"]})
        jowner.update({i: p["pipeline_id"] for i in p["junction_piece_ids"]})

    urecs, ugeoms, uowner = [], [], {}
    for u in dec["uncertain"]:
        paths = [np.asarray(lines[i]["xy"]) for i in u["line_ids"]] + [np.asarray(junction[i]["xy"]) for i in u["junction_piece_ids"]]
        chains, _ = join(paths, settings.agent.join_max_gap_px)
        g = vector.pix2geo(MultiLineString([LineString(c) for c in chains]), m.transform)
        urecs.append(dict(uncertain_id=u["uncertain_id"], reason=u["reason"], label=u["label"],
                          length_km=round(vector.length_km(g, m.crs), 3), n_lines=len(u["line_ids"]), n_parts=len(chains),
                          source_line_ids=json.dumps(u["line_ids"]), map_id=m.id))
        ugeoms.append(g)
        uowner.update({i: u["uncertain_id"] for i in u["line_ids"]})

    layers = {"pipelines": vector.frame(recs, geoms, m.crs, PIPELINE_COLUMNS),
              "uncertain": vector.frame(urecs, ugeoms, m.crs, UNCERTAIN_COLUMNS),
              "text": vector.frame([{k: t[k] for k in TEXT_COLUMNS} for t in text],
                                   [vector.pix2geo(Polygon(t["quad"]), m.transform) for t in text], m.crs, TEXT_COLUMNS)}
    types = {"pipelines": "MultiLineString", "uncertain": "MultiLineString", "text": "Polygon"}
    if settings.output.include_candidates:
        layers["candidate_lines"] = vector.frame(
            [dict({k: l[k] for k in line_columns(lines)}, pipeline_id=owner.get(l["line_id"]), uncertain_id=uowner.get(l["line_id"]))
             for l in lines],
            [vector.pix2geo(LineString(l["xy"]), m.transform) for l in lines], m.crs,
            dict(line_columns(lines), pipeline_id="object", uncertain_id="object"))
        layers["junction_pieces"] = vector.frame(
            [dict({k: l[k] for k in JUNCTION_COLUMNS}, pipeline_id=jowner.get(l["junction_piece_id"])) for l in junction],
            [vector.pix2geo(LineString(l["xy"]), m.transform) for l in junction], m.crs, dict(JUNCTION_COLUMNS, pipeline_id="object"))
        types.update(candidate_lines="LineString", junction_pieces="LineString")
    run_dir = Path(state["run_dir"])
    gpkg = vector.write_gpkg(run_dir / "pipelines.gpkg", layers, types)

    if settings.output.previews:
        img, s = vector.preview_base(m)
        for l in lines:
            if l["line_id"] not in owner and l["line_id"] not in uowner:
                cv2.polylines(img, [(np.asarray(l["xy"]) * s).astype(np.int32)], False, (150, 160, 190), 1, cv2.LINE_AA)
        for l in lines:
            if l["line_id"] in uowner:
                cv2.polylines(img, [(np.asarray(l["xy"]) * s).astype(np.int32)], False, (240, 140, 0), 2, cv2.LINE_AA)
        for l in lines:
            if l["line_id"] in owner:
                cv2.polylines(img, [(np.asarray(l["xy"]) * s).astype(np.int32)], False, (215, 20, 30), 2, cv2.LINE_AA)
        vector.save_preview(run_dir / "preview_pipelines.png", img)

    by = {}
    for r in recs:
        by.setdefault(r["commodity"], dict(n=0, km=0.0))
        by[r["commodity"]]["n"] += 1
        by[r["commodity"]]["km"] = round(by[r["commodity"]]["km"] + r["length_km"], 1)
    result = dict(gpkg=str(gpkg), crs=m.crs.to_string(), layers={k: len(v) for k, v in layers.items()},
                  n_pipelines=len(recs), pipelines_km=round(sum(r["length_km"] for r in recs), 1), by_commodity=by,
                  n_uncertain=len(urecs),
                  decision_problems=len(problems))
    (run_dir / "result.json").write_text(json.dumps(dict(result, image=state["image"], sheet=state["sheet"],
                                                         agent={k: v for k, v in state["agent"].items() if k != "final_message"},
                                                         problems=problems), indent=1))
    out = dict(result=result)
    if problems:
        out["warnings"] = [f"decision file: {p}" for p in problems]
    return out
