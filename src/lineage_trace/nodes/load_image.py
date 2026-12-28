"""Node 1 - load_image: read the georeferenced image and measure the sheet.

Checks that the image is georeferenced 8-bit RGB, masks the black collar that warping leaves around a scan, and takes
the three sheet-level measurements both branches need:
  printing_screens  does the sheet print tints as dot screens (FPC 1953 / 1955: yes; Kentucky 1919 / 1924: no)
  line_width_px     nominal width of the black linework, 3-6 px (5 when there are no screens, as in the research)
  colour_share      share of the ink that is strongly coloured (picks the text passes on sheets without screens)
"""
from __future__ import annotations

import numpy as np

from .. import lines as ic
from ..raster import km_per_pixel, load_map
from ..text import imops


def run(state: dict, settings) -> dict:
    m = load_map(state["image_path"])
    h, w = m.shape
    screens = bool(ic.has_screens(m.rgb))
    scale = float(ic.line_scale(m.rgb)) if screens else 5.0
    small = m.rgb[::8, ::8]
    L, chroma, paper = imops.lab_parts(np.ascontiguousarray(small))
    ink = (L < paper[0] - 18) | (chroma > 25)
    colour = float(((chroma > 50) & ink).sum() / max(ink.sum(), 1))     # strongly coloured ink (1924 3.9 %, 1919 1.3 %)
    return dict(
        image=dict(map_id=m.id, path=str(m.path), width=int(w), height=int(h), megapixels=round(h * w / 1e6, 1),
                   crs=m.crs.to_string(), transform=[float(v) for v in tuple(m.transform)[:6]],
                   km_per_px=round(km_per_pixel(m), 5), valid_share=round(float(m.valid.mean()), 4)),
        sheet=dict(printing_screens=screens, line_width_px=scale, colour_share=round(colour, 3)),
    )
