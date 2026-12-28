"""Step 06: overview and tiles for the model.

Ported from the prompt kit v2h5 (`tools/prep/tiles.py`): reads the run's `prep/` folder (`common.Ctx`).

- overview.jpg: the whole scan at most 2000 px wide, the map face outlined.
- overview_grid.jpg: the same with the tile grid and tile names, so the model can ask for a tile
  by name after looking at the overview.
- the tile grid: 1024 x 1024 px with 128 px overlap, named rNN_cNN. Tiles with less than 1% scanned (not
  warp fill) pixels are skipped. The kit also wrote each tile as tiles/<name>.jpg for the model to open; here the
  agent looks at any region with `view_map`, so the tile images are not written. The grid and its names stay:
  step 08 counts the target's line per tile, and the summary draws the tile map.
- crops.csv: name, col0, row0, col1, row1, purpose, for every image written (tiles and the
  sample crops of earlier steps), in pixel coordinates of the input GeoTIFF.

1024 px is a compute bound (C): the size a model sees without downscaling. The overlap keeps any
symbol shorter than 128 px whole in at least one tile.

Writes 06_tiles/: overview.jpg, overview_grid.jpg, crops.csv, step.json.
"""
import csv

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

from . import common as C


def run(ctx):
    step = C.Step(ctx, "06_tiles")
    fill = C.load_mask(C.need(C.step_dir(ctx, "01_inputs") / "fill.npz", "inspect_inputs.py"))
    face_p = C.step_dir(ctx, "03_frame") / "face.npz"
    face = C.load_mask(face_p) if face_p.exists() else None
    rgb = C.read_rgb(ctx.map)
    H, W = fill.shape
    T = step.param("tile_px", 1024, "C", "the image size a model sees without downscaling")
    ov = step.param("overlap_px", 128, "C", "symbols shorter than this stay whole in one tile")
    min_valid = step.param("min_valid_share", 0.01, "R", "skip tiles that are almost all warp fill")
    ow = step.param("overview_px", 2000, "C", "overview width")

    img, sc = C.downscale(Image.fromarray(rgb), ow)
    if face is not None:
        small = np.array(Image.fromarray(face.astype(np.uint8) * 255).resize(img.size, Image.NEAREST)) > 0
        edge = small ^ ndi.binary_erosion(small, iterations=2)
        arr = np.array(img)
        arr[edge] = (0, 200, 255)
        img = Image.fromarray(arr)
    img.save(step.dir / "overview.jpg", quality=88)

    stride = T - ov
    rows = list(range(0, max(1, H - ov), stride))
    cols = list(range(0, max(1, W - ov), stride))
    grid = img.copy()
    d = ImageDraw.Draw(grid)
    records = []
    for i, r0 in enumerate(rows):
        for j, c0 in enumerate(cols):
            r1, c1 = min(H, r0 + T), min(W, c0 + T)
            if (~fill[r0:r1, c0:c1]).mean() < min_valid:
                continue
            name = f"r{i:02d}_c{j:02d}"
            records.append((name, c0, r0, c1, r1, "tile"))
            d.rectangle([c0 * sc, r0 * sc, c1 * sc, r1 * sc], outline=(255, 0, 200), width=1)
            d.text((c0 * sc + 3, r0 * sc + 2), name, fill=(255, 0, 200))
    grid.save(step.dir / "overview_grid.jpg", quality=88)

    # sample crops written by earlier steps
    for c in C.read_json(C.step_dir(ctx, "04_colours") / "clusters.json")["colours"] \
            if (C.step_dir(ctx, "04_colours") / "clusters.json").exists() else []:
        if "sample_block" in c:
            records.append((f"04_colours/colour_{c['id']}_sample", *c["sample_block"], "colour sample"))
    with open(step.dir / "crops.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["name", "col0", "row0", "col1", "row1", "purpose"])
        w.writerows(records)
    n_t = sum(1 for r in records if r[5] == "tile")
    step.log(f"{n_t} tiles of {len(rows) * len(cols)} in the grid ({len(rows)} rows x {len(cols)} cols)")
    step.result("tiles", n_t)
    step.result("grid", [len(rows), len(cols)])
    step.finish()

