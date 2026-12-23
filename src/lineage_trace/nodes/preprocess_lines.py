"""Node 2a - preprocess_lines: the ink mask (which pixels are drawn linework).

This is the image preprocessing of the line branch, and it shares nothing with the text branch: light blur, CIE Lab
with the sheet's paper colour, local background, then the colour-aware ink mask (screen-aware `ink_lines_v3` on sheets
with printing screens, `ink_lines_v2` otherwise), fills dropped and hubs kept, scan collar masked out.
No contrast stretch, CLAHE, denoising, binarising or up-scaling: none of them held up in the benchmark.

Writes lines/ink_mask.npz (bit-packed mask) for the extraction node and lines/ink_mask.png for looking at.

Then the sheet is measured with the prep steps of the prompt kit (`lineage_trace.prep`, settings `prep.enabled`):
paper and ink, map face, ink colours, stroke widths and dashes, tile grid, role of each colour, and the offset of
the printed lines from the run's state / county files and the graticule. They write
prep/<NN_step>/ in the run folder. The tracer keeps its own ink mask; extract_lines takes the map face and the ink
colour of each line from the prep. If a prep step fails, the rest of the prep is skipped with a warning and the
workflow goes on without those attributes."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .. import lines as ic
from .. import prep
from ..raster import load_map
from ..status import progress


def save_mask(path: Path, mask: np.ndarray) -> None:
    np.savez_compressed(path, bits=np.packbits(mask), shape=np.array(mask.shape))


def load_mask(path: Path) -> np.ndarray:
    with np.load(path) as z:
        h, w = (int(v) for v in z["shape"])
        return np.unpackbits(z["bits"], count=h * w).reshape(h, w).astype(bool)


def run(state: dict, settings) -> dict:
    m = load_map(state["image_path"])
    sheet = state["sheet"]
    screens = sheet["printing_screens"]
    mask, scale, max_width = ic.ink_mask(m.rgb, valid=m.valid, scale=sheet["line_width_px"] if screens else None,
                                         screens=screens)
    out = Path(state["run_dir"]) / "lines"
    out.mkdir(parents=True, exist_ok=True)
    save_mask(out / "ink_mask.npz", mask)
    if settings.output.previews:
        cv2.imwrite(str(out / "ink_mask.png"), np.where(mask, 0, 255).astype(np.uint8))
    update = dict(line_prep=dict(ink_mask=str(out / "ink_mask.npz"), scale=float(scale), max_width=int(max_width),
                                 ink_share=round(float(mask.mean()), 4),
                                 variant="ink_lines_v3" if screens else "ink_lines_v2"))
    del mask
    if settings.prep.enabled:
        ctx = prep.Ctx(label=state["run_id"], map=state["image_path"], root=Path(state["run_dir"]) / "prep",
                       date=state.get("map_date"), support=state.get("support_files") or None)
        info = prep.run_all(ctx, lambda done, total, name: progress(state, "preprocess_lines", done, total,
                                                                    f"prep steps done (next: {name})"))
        update["prep"] = info
        if info["error"]:
            update["warnings"] = [f"prep stopped at {info['error']['step']} ({info['error']['error']}); the steps "
                                  f"after it were skipped, and the lines go without the attributes they give"]
    return update
