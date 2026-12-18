"""Node 2b - preprocess_text: plan the OCR passes and make the page variants the OCR reads.

This is the image preprocessing of the text branch. It is different from the line preprocessing in every step:
the sheet is cut into 1024 px tiles (128 px overlap), and for every tile the variants its passes need are made:
  dl      long straight lines painted out, so lettering on a line is freed
  bk      black ink only (colour, tints, dot screens painted out), then lines painted out    - sheets with screens
  green / red   one ink colour drawn black on white                                       - sheets without screens
Which variants and passes: from the sheet measurements (text/recipes.py). Squeezing and turning the page are part of
the single OCR passes and happen in extract_text.

Writes text/pages/t00000.npz ... (each variant stored exactly, as its difference from the tile) and returns the plan."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

from ..raster import load_map, make_tiles
from ..status import progress
from ..text import pages, recipes


def plan(sheet: dict, settings, n_tiles_fn) -> dict:
    """profile, pass specs and voting rules for this sheet (research: fastmap.run_map)"""
    ts = settings.text
    props = dict(screens=bool(sheet["printing_screens"]), line_width=sheet["line_width_px"] or 3.0,
                 colour_share=sheet["colour_share"])
    if ts.mode == "quality":
        kind = "screens" if props["screens"] else "plain"
        side = 1536 if props["screens"] and props["line_width"] >= 4.5 else 2048
        specs = recipes.quality_specs(kind, side)
        profile = f"quality_{kind}"
        rules = dict(one_digit_votes=3, word_votes=2)
    else:
        profile = recipes.pick_profile(props)
        specs = recipes.PROFILES[profile]
        rules = dict(one_digit_votes=2, word_votes=1, word_conf=0.8)
    n = n_tiles_fn()
    use_doctr = ts.mode == "quality" and (ts.doctr == "on" or (ts.doctr == "auto" and n <= 36))   # ~10 min budget
    return dict(mode=ts.mode, profile=profile, specs=[list(s) for s in specs], rules=rules, doctr=bool(use_doctr),
                n_tiles=n, tile=ts.tile, overlap=ts.overlap, variants=sorted({s[0] for s in specs} - {"sq"} | {"dl"}))


# ------------------------------------------------------------------ exact, compact storage of the variants
def pack(rgb: np.ndarray, srcs: dict) -> dict:
    """each variant as the pixels in which it differs from the tile (or whole, when most pixels differ)"""
    out = {}
    for name, v in srcs.items():
        changed = (v != rgb).any(2)
        if changed.mean() > 0.5:
            out[f"{name}__full"] = v
        else:
            out[f"{name}__mask"] = np.packbits(changed)
            out[f"{name}__vals"] = v[changed]
    return out


def unpack(rgb: np.ndarray, z) -> dict:
    out = {}
    for key in z.files:
        name, kind = key.split("__")
        if kind == "full":
            out[name] = z[key]
        elif kind == "mask":
            changed = np.unpackbits(z[key], count=rgb.shape[0] * rgb.shape[1]).reshape(rgb.shape[:2]).astype(bool)
            v = rgb.copy()
            v[changed] = z[f"{name}__vals"]
            out[name] = v
    return out


def load_variants(pages_dir: str | Path, idx: int, rgb: np.ndarray) -> dict:
    with np.load(Path(pages_dir) / f"t{idx:05d}.npz") as z:
        return unpack(rgb, z)


def run(state: dict, settings) -> dict:
    m = load_map(state["image_path"])
    h, w = m.shape
    ts = settings.text
    tiles = make_tiles(h, w, ts.tile, ts.overlap, m.valid)
    p = plan(state["sheet"], settings, lambda: len(tiles))
    need = {s[0] for s in p["specs"]}
    out = Path(state["run_dir"]) / "text" / "pages"
    out.mkdir(parents=True, exist_ok=True)
    st = os.stat(state["image_path"])
    sig = hashlib.sha1(json.dumps([str(state["image_path"]), st.st_size, int(st.st_mtime), ts.tile, ts.overlap,
                                   sorted(need)]).encode()).hexdigest()[:12]
    sig_file = out / "signature.txt"
    fresh = not (sig_file.exists() and sig_file.read_text() == sig)
    for t in tiles:
        f = out / f"t{t.idx:05d}.npz"
        if fresh or not f.exists():
            img = np.ascontiguousarray(m.rgb[t.y0:t.y1, t.x0:t.x1])
            tmp = out / f"t{t.idx:05d}.part.npz"       # written whole, then renamed: a killed run leaves no half file
            np.savez_compressed(tmp, **pack(img, pages.sources(img, need)))
            os.replace(tmp, f)
        if t.idx % 5 == 0 or t.idx == len(tiles) - 1:
            progress(state, "preprocess_text", t.idx + 1, len(tiles), "tiles")
    sig_file.write_text(sig)
    return dict(text_prep=dict(p, pages_dir=str(out), signature=sig))
