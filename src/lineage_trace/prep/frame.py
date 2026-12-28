"""Step 03: frame (neat line) and map face.

Ported from the prompt kit v2h5 (`tools/prep/frame.py`): reads the run's `prep/` folder (`common.Ctx`).

1. Frame lines = the union of the connected ink components that span at least half the scanned
   area in either direction. A frame's sides can belong to different components (a side can
   be joined to a strip or inset drawn outside the map), and dark-only ink breaks thin
   frame lines, so all ink is used.
2. A printed frame may have small breaks (faded thin line). The union is closed with gaps g of
   0, 2, 4, 8, 16, 32 px (dilate by g/2, fill holes, erode by g/2). The enclosed area jumps when the
   frame closes and then grows only slowly; g is the smallest gap after which the area grows by
   less than 5%. An inner closed outline (a coastline or state outline) can enclose 20% on its own, so
   the first gap that passes is not enough. If the plateau encloses less than 20% of the scanned
   area, there is no closed frame and the face is the whole scanned area.
3. Frame band: going inward from the frame's outer edge, the share of frame pixels at each
   distance. The band ends where that share last exceeds one half (this spans a double neat line
   and its gap). Map face = the enclosed area deeper than the band.
4. Panels (legend, title, index boxes) are not detected here. Tests on paper regions found
   graticule cells and missed legend boxes that a warp tilted and whose lines have breaks. The
   model marks panels on the overview instead.

Writes 03_frame/: face.npz, layout.json, overview_layout.jpg, corner_*.jpg, step.json.
"""

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

from . import common as C


def bbox(mask):
    rows, cols = np.any(mask, 1), np.any(mask, 0)
    r0, r1 = np.argmax(rows), len(rows) - np.argmax(rows[::-1])
    c0, c1 = np.argmax(cols), len(cols) - np.argmax(cols[::-1])
    return int(c0), int(r0), int(c1), int(r1)


def run(ctx):
    step = C.Step(ctx, "03_frame")
    d1, d2 = C.step_dir(ctx, "01_inputs"), C.step_dir(ctx, "02_ink")
    fill = C.load_mask(C.need(d1 / "fill.npz", "inspect_inputs.py"))
    ink = C.load_mask(C.need(d2 / "ink.npz", "ink.py"))
    drop = np.load(d2 / "drop.npy").astype(np.float32) / 2
    valid = ~fill
    H, W = valid.shape
    vc0, vr0, vc1, vr1 = bbox(valid)

    span = step.param("frame_span", 0.5, "R", "a frame candidate spans at least this share of the scanned area")
    min_enclosed = step.param("min_enclosed", 0.2, "R", "a closed frame encloses at least this share of the scanned area")
    gaps = step.param("gap_search_px", [0, 2, 4, 8, 16, 32], "C", "breaks in the frame line closed, smallest first")
    lab, n = ndi.label(ink, structure=np.ones((3, 3)))
    objs = ndi.find_objects(lab)
    spanning = np.zeros(n + 1, bool)
    for i, s in enumerate(objs, 1):
        if s is None:
            continue
        if (s[1].stop - s[1].start) >= span * (vc1 - vc0) or (s[0].stop - s[0].start) >= span * (vr1 - vr0):
            spanning[i] = True
    step.log(f"{int(spanning.sum())} spanning component(s) among {n} ink components")
    need_px = min_enclosed * valid.sum()
    best = None
    if spanning.any():
        mask = spanning[lab]
        fb0 = bbox(mask)
        pad = max(gaps) + 2
        c0, r0 = max(0, fb0[0] - pad), max(0, fb0[1] - pad)
        c1, r1 = min(W, fb0[2] + pad), min(H, fb0[3] + pad)
        s = (slice(r0, r1), slice(c0, c1))
        comp = mask[s]
        grow = step.param("plateau_growth", 0.05, "R", "the enclosed area has stopped growing below this")
        runs = []
        for g in gaps:
            if g == 0:
                filled = ndi.binary_fill_holes(comp)
            else:
                r = g / 2
                dil = ndi.distance_transform_edt(~comp) <= r
                filled = ndi.distance_transform_edt(ndi.binary_fill_holes(dil)) > r
                filled |= comp
            enclosed = int(filled.sum() - comp.sum())
            runs.append((g, enclosed, filled))
            step.log(f"  gap closing {g} px: encloses {enclosed / valid.sum():.1%} of scanned area")
        k = len(runs) - 1
        for j in range(len(runs)):
            if all(runs[m][1] <= runs[j][1] * (1 + grow) for m in range(j + 1, len(runs))):
                k = j
                break
        g, enclosed, filled = runs[k]
        best = (None, s, enclosed, comp, filled, g)
    face = np.zeros((H, W), bool)
    layout = dict(method=None)
    if best is not None and best[2] >= need_px:
        i, s, enclosed, comp, filled, gap_used = best
        full = np.zeros((H, W), bool)
        full[s] = filled
        comp_full = np.zeros((H, W), bool)
        comp_full[s] = comp
        din = ndi.distance_transform_edt(full)
        dmax = int(0.05 * min(H, W))
        share = []
        for dd in range(1, dmax + 1):
            ring = (din > dd - 1) & (din <= dd)
            nr = ring.sum()
            share.append(comp_full[ring].sum() / nr if nr else 0.0)
        share = np.array(share)
        above = np.nonzero(share > 0.5)[0]
        band = int(above[-1] + 1) if len(above) else 0
        # the band must be the frame, not a solid region: stop at the first long run below one half
        if len(above):
            runs = np.split(above, np.nonzero(np.diff(above) > max(3, band // 3 + 1))[0] + 1)
            band = int(runs[0][-1] + 1) if len(runs) > 1 and runs[1][0] > 0.02 * min(H, W) else band
        margin = step.param("face_margin_px", 1, "C", "pixels inside the band also dropped (antialiasing)")
        face = full & (din > band + margin)
        flab, fn = ndi.label(face)
        if fn > 1:
            sizes = ndi.sum(face, flab, range(1, fn + 1))
            face = flab == (1 + int(np.argmax(sizes)))
        layout.update(method="closed frame", gap_closed_px=gap_used, frame_bbox=list(bbox(comp_full)), frame_band_px=band,
                      band_share_profile=[round(float(x), 2) for x in share[:max(band + 10, 20)]])
        step.log(f"closed frame found; band {band} px; face {face.sum() / valid.sum():.1%} of scanned area")
    else:
        face = ndi.binary_erosion(valid, iterations=3)
        layout.update(method="no closed frame: face = scanned area")
        step.log("no closed frame found; face = whole scanned area")

    C.save_mask(step.dir / "face.npz", face)
    fb = bbox(face)
    layout.update(face_bbox=list(fb), face_fraction_of_scanned=float(face.sum() / valid.sum()))

    layout["panels"] = None
    layout["panels_note"] = ("not detected automatically: paper-region tests found graticule cells and "
                             "missed tilted, broken legend boxes; the model marks panels on the overview")
    C.write_json(step.dir / "layout.json", layout)

    # check images
    rgb = C.read_rgb(ctx.map)
    img, sc = C.downscale(Image.fromarray(rgb), 2500)
    d = ImageDraw.Draw(img)
    small = np.array(Image.fromarray(face.astype(np.uint8) * 255).resize(img.size, Image.NEAREST)) > 0
    sedge = small ^ ndi.binary_erosion(small, iterations=2)
    arr = np.array(img)
    arr[sedge] = (0, 200, 255)
    img = Image.fromarray(arr)
    d = ImageDraw.Draw(img)
    edge = face ^ ndi.binary_erosion(face, iterations=2)
    img.save(step.dir / "overview_layout.jpg", quality=88)
    # native crops at the four face extremes, face boundary in cyan
    ys, xs = np.nonzero(edge)
    S = 600
    corners = dict(top_left=np.argmin(xs + ys), top_right=np.argmin(-xs + ys),
                   bottom_left=np.argmin(xs - ys), bottom_right=np.argmax(xs + ys))
    for name, k in corners.items():
        cy, cx = int(ys[k]), int(xs[k])
        r0, c0 = max(0, cy - S // 2), max(0, cx - S // 2)
        crop = rgb[r0:r0 + S, c0:c0 + S].copy()
        e = edge[r0:r0 + S, c0:c0 + S]
        crop[e] = (0, 200, 255)
        Image.fromarray(crop).save(step.dir / f"corner_{name}.jpg", quality=90)
    step.result("method", layout["method"])
    step.finish()

