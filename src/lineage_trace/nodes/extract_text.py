"""Node 3 - extract_text: run the text models and turn their readings into label objects.

Per tile: the PP-OCR passes of the plan on the prepared page variants (PP-OCRv6 medium on the main upright pass,
PP-OCRv6 small on the others in quality mode; PP-OCRv5 mobile in fast mode), optionally docTR, then the object logic:
readings clustered into labels, text voted over the passes, gazetteer correction, number rules. Only real names and
numbers are kept. Every tile's readings are cached, so a run that was stopped continues where it was.

Writes into text/:
  text.gpkg   layer `text`: one polygon per label (text, kind, conf, votes, ocr_text, angle_deg, height_px, lon, lat)
  text.csv    the same table
  text.json   the labels in pixel coordinates (for the agent and the result)
  boxes.npz   where the lettering is, for the line branch: `quads` with `kind` 0 = a kept label, 1 = a label object
              that at least two OCR passes found (kept or not), 2 = a single reading with conf >= min_conf;
              `nchar` = letters and digits read in the box
  run.json, preview.png"""
from __future__ import annotations

import csv
import json
import math
import os
import pickle
import time
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon

from .. import vector
from ..raster import load_map, lonlat_fn, make_tiles
from ..status import progress
from ..text import gazetteer as TL
from ..text import objects, ocr, recipes
from .preprocess_text import load_variants

COLUMNS = dict(text_id="int64", text="object", kind="object", conf="float64", votes="int64", ocr_text="object",
               angle_deg="float64", height_px="float64", lon="float64", lat="float64")


def run(state: dict, settings) -> dict:
    t0 = time.time()
    m = load_map(state["image_path"])
    h, w = m.shape
    prep, ts = state["text_prep"], settings.text
    specs = [tuple(s) for s in prep["specs"]]
    ocr.set_weights_dir(settings.weights_dir)
    tiles = make_tiles(h, w, prep["tile"], prep["overlap"], m.valid)
    assert len(tiles) == prep["n_tiles"], "tiling changed between preprocess_text and extract_text"
    out = Path(state["run_dir"]) / "text"
    cache = out / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    key = f"{prep['signature']}_{prep['profile']}_{int(prep['doctr'])}_{ts.min_conf}"
    ll = lonlat_fn(m)
    k = state["image"]["km_per_px"] if not m.crs.is_geographic else \
        111.2 * abs(m.transform.a) * math.cos(math.radians(m.transform.f + m.transform.e * h / 2))
    objs, quads, kinds, nchar, t_ocr = [], [], [], [], 0.0

    def box(d, kind):
        quads.append(np.asarray(d["q"], np.float32) + [t.x0, t.y0])
        kinds.append(kind)
        nchar.append(sum(ch.isalnum() for ch in d["t"]))

    for ti, t in enumerate(tiles):
        cf = cache / f"{key}_{ti:05d}.pkl"
        if cf.exists():
            dets, sec = pickle.loads(cf.read_bytes())
        else:
            a = time.time()
            img = np.ascontiguousarray(m.rgb[t.y0:t.y1, t.x0:t.x1])
            dets = [d for d in ocr.run_specs(img, specs, srcs=load_variants(prep["pages_dir"], t.idx, img))
                    if d["c"] >= ts.min_conf]
            if prep["doctr"]:
                from ..text.doctr_model import doctr_median
                dets += [d for d in doctr_median(img, settings.weights_dir / "doctr") if d["c"] >= ts.min_conf]
            sec = time.time() - a
            tmp = cache / f"{key}_{ti:05d}.part"
            tmp.write_bytes(pickle.dumps((dets, sec)))
            os.replace(tmp, cf)
        t_ocr += sec
        for d in dets:                                   # every reading's box
            box(d, 2)
        ref = TL.MapRef(lambda x, y, t=t: (lambda lo_la: (lo_la[1], lo_la[0]))(ll(t.x0 + x, t.y0 + y)), k, name=m.id)
        # every label object the clustering finds, before the rules that decide what is a real name or number:
        # those that two or more passes found are lettering for the line branch, whatever they say
        for d in objects.recipe4_from_dets(dets, ref, leading_zero=True, one_digit_votes=0, word_votes=0, lex_votes=0, lex=False):
            if d["npass"] >= 2:
                box(d, 1)
        res = objects.recipe4_from_dets(dets, ref, strict_words=ts.strict, **prep["rules"])
        for d in res:
            q = np.asarray(d["q"], np.float32)
            cx, cy = q.mean(0)
            if not t.in_core(t.x0 + cx, t.y0 + cy):
                continue
            objs.append(dict(d, q=(q + [t.x0, t.y0]).round(1).tolist()))
            box(d, 0)
        progress(state, "extract_text", ti + 1, len(tiles), "tiles")

    # ------------------------------------------------------------------ write
    recs, geoms, px = [], [], []
    for i, d in enumerate(objs):
        q = np.asarray(d["q"], np.float32)
        g = vector.pix2geo(Polygon(q), m.transform)
        v = q[1] - q[0]
        lon, lat = ll(*q.mean(0))
        recs.append(dict(text_id=i, text=d["t"], kind=recipes.kind_of(d), conf=round(float(d["c"]), 3),
                         votes=int(d.get("votes", 1)), ocr_text=d.get("t_ocr", d["t"]),
                         angle_deg=round(math.degrees(math.atan2(-v[1], v[0])), 1),
                         height_px=round(float(np.linalg.norm(q[3] - q[0])), 1), lon=float(lon), lat=float(lat)))
        geoms.append(g)
        px.append(dict(recs[-1], quad=q.round(1).tolist(), x=round(float(q[:, 0].mean()), 1), y=round(float(q[:, 1].mean()), 1)))
    vector.write_gpkg(out / "text.gpkg", {"text": vector.frame(recs, geoms, m.crs, COLUMNS)}, {"text": "Polygon"})
    with open(out / "text.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(COLUMNS))
        wr.writeheader()
        wr.writerows(recs)
    (out / "text.json").write_text(json.dumps(px))
    np.savez_compressed(out / "boxes.npz", quads=np.asarray(quads, np.float32).reshape(-1, 4, 2),
                        kind=np.asarray(kinds, np.uint8), nchar=np.asarray(nchar, np.int32))
    if settings.output.previews:
        img, s = vector.preview_base(m)
        vector.save_preview(out / "preview.png", vector.draw_polys(img, [Polygon(np.asarray(d["q"])) for d in objs], s, thickness=1))
    by_kind = {kk: sum(r["kind"] == kk for r in recs) for kk in sorted({r["kind"] for r in recs})}
    info = dict(map=m.path.name, mode=prep["mode"], profile=prep["profile"], specs=prep["specs"], doctr=prep["doctr"],
                tiles=len(tiles), strict=ts.strict, n_objects=len(recs), by_kind=by_kind,
                n_boxes={k: int(kinds.count(i)) for i, k in enumerate(("labels", "seen_by_2_passes", "readings"))}, seconds=dict(this_run=round(time.time() - t0, 1), ocr_sum_of_tiles=round(t_ocr, 1)))
    (out / "run.json").write_text(json.dumps(info, indent=1))
    return dict(text=dict(gpkg=str(out / "text.gpkg"), csv=str(out / "text.csv"), json=str(out / "text.json"),
                          boxes=str(out / "boxes.npz"), n_objects=len(recs), by_kind=by_kind,
                          ocr_seconds=round(t_ocr, 1)))
