"""Step 04: ink colours.

Ported from the prompt kit v2h5 (`tools/prep/colours.py`): reads the run's `prep/` folder (`common.Ctx`).

1. Core ink pixels: ink inside the map face whose distance to the local paper is at least 90% of
   the largest in its 3x3 neighbourhood. Edge pixels blend ink with paper (antialiasing, scan
   blur) and would smear every colour toward the paper.
2. Colour modes: a 3-D histogram of the core pixels in Lab (bins 2.5 x 2 x 2), lightly smoothed.
   Every local maximum holding at least 0.2% of the core pixels is a candidate colour.
3. Two candidates are one colour when the histogram has no valley between them: the density along
   the straight line between them never drops below half the lower peak. (A relative test, so no
   colour-distance constant is needed; it merges the ramp from a dark ink core to its lighter
   edges.)
4. Every ink pixel in the face gets the nearest colour (delta E 76). Clipped pixels (0,0,0: the
   scanner saturated) are left out of the histogram, where they form a spike of their own apart
   from the same ink's unclipped pixels, and are given to the darkest colour.
5. Two traits per colour, measured, not judged: isolated_share (pixels with at most one
   same-colour neighbour in 3x3; scan speckle is high, strokes low, stipple in between) and
   drop_below_paper (local paper L minus the colour's L; negative = lighter than the paper,
   which printed ink is not).

Colours are not merged further. Touching is reported (touches[j][i] = share of colour j's
pixels with a colour-i neighbour) but is not a merge rule: coloured areas outlined in another
ink touch it on much of their area. One printed ink can also serve two symbols (a line ink
printed solid for lines and screened for an area tint), so a colour is not a symbol.

What a colour is (line ink, area tint, stipple, text) is not decided here: scales.py measures
stroke widths per colour, and the model looks at the sample crops.

Writes 04_colours/: labels.npy (uint8; 0 = not ink or outside the face, k = colour k),
clusters.json, palette.png, colour_<k>_overview.png, colour_<k>_sample.jpg, step.json.
"""

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

from . import common as C


def run(ctx):
    step = C.Step(ctx, "04_colours")
    for old in list(step.dir.glob("colour_*_overview.png")) + list(step.dir.glob("colour_*_sample.jpg")):
        old.unlink()  # a rerun may find fewer colours
    d2, d3 = C.step_dir(ctx, "02_ink"), C.step_dir(ctx, "03_frame")
    ink = C.load_mask(C.need(d2 / "ink.npz", "ink.py"))
    face = C.load_mask(C.need(d3 / "face.npz", "frame.py"))
    strength = np.load(d2 / "strength.npy")
    rgb = C.read_rgb(ctx.map)
    lab = C.rgb_to_lab(rgb)
    H, W = ink.shape
    m = ink & face

    # 1. core pixels
    core_frac = step.param("core_fraction", 0.9, "R", "core = at least this share of the 3x3 maximum distance to paper")
    core = m & (strength >= core_frac * ndi.maximum_filter(strength, size=3))
    clipped = (rgb[..., 0] == 0) & (rgb[..., 1] == 0) & (rgb[..., 2] == 0) & m
    step.result("clipped_share_of_ink", float(clipped.sum() / max(1, m.sum())))
    core &= ~clipped
    rng = np.random.default_rng(0)
    cy, cx = np.nonzero(core)
    n_s = step.param("sample_pixels", 1_500_000, "C", "core pixels used for the histogram")
    pick = rng.choice(len(cy), size=min(n_s, len(cy)), replace=False)
    S = lab[cy[pick], cx[pick]]
    step.result("core_pixels", int(len(cy)))

    # 2. histogram modes
    bw = step.param("bin_width", [2.5, 2.0, 2.0], "R", "Lab bin widths: about the just-noticeable difference")
    lo = np.floor(np.percentile(S, 0.1, axis=0)) - 4
    hi = np.ceil(np.percentile(S, 99.9, axis=0)) + 4
    edges = [np.arange(lo[i], hi[i] + bw[i], bw[i]) for i in range(3)]
    hist, _ = np.histogramdd(S, bins=edges)
    hs = ndi.gaussian_filter(hist, 1.0)
    min_share = step.param("min_peak_share", 0.002, "R", "a colour holds at least this share of the core pixels")
    # peak height compared with the smoothed mass: mass of a peak ~ height * (2 pi)^1.5 * sigma^3 bins
    is_max = (hs == ndi.maximum_filter(hs, size=3)) & (hs > 0)
    pk = np.argwhere(is_max)
    mass = np.array([hist[max(0, p[0] - 1):p[0] + 2, max(0, p[1] - 1):p[1] + 2, max(0, p[2] - 1):p[2] + 2].sum()
                     for p in pk])
    keep = mass >= min_share * len(S)
    pk, heights = pk[keep], hs[tuple(pk[keep].T)]
    order = np.argsort(-heights)
    pk, heights = pk[order], heights[order]
    step.log(f"{len(pk)} histogram peak(s) above {min_share:.1%} of core pixels")

    # 3. merge peaks without a valley between them
    valley = step.param("valley_ratio", 0.5, "R", "two peaks are separate colours if the density between "
                                                   "them drops below this share of the lower peak")
    parent = list(range(len(pk)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for j in range(len(pk)):
        for i in range(j):
            t = np.linspace(0, 1, 25)[:, None]
            path = np.round(pk[i] * (1 - t) + pk[j] * t).astype(int)
            dens = hs[tuple(path.T)].min()
            if dens >= valley * min(heights[i], heights[j]):
                parent[j] = root(i)
                break
    groups = {}
    for j in range(len(pk)):
        groups.setdefault(root(j), []).append(j)
    centres_bin = [pk[g[0]] for g in groups.values()]  # highest peak of each group
    centres = np.array([[edges[i][p[i]] + bw[i] / 2 for i in range(3)] for p in centres_bin], np.float32)

    # 4. assign every ink pixel in the face
    labels = np.zeros((H, W), np.uint8)
    dist = np.zeros((H, W), np.float16)
    for r0 in range(0, H, 512):
        r1 = min(H, r0 + 512)
        mm = m[r0:r1]
        if not mm.any():
            continue
        v = lab[r0:r1][mm]
        d = np.linalg.norm(v[:, None, :] - centres[None], axis=2)
        k = np.argmin(d, 1)
        lab_rows = np.zeros(mm.shape, np.uint8)
        lab_rows[mm] = k + 1
        labels[r0:r1] = lab_rows
        dd = np.zeros(mm.shape, np.float16)
        dd[mm] = d[np.arange(len(k)), k]
        dist[r0:r1] = dd
    darkest = int(np.argmin(centres[:, 0])) + 1
    labels[clipped] = darkest

    # refine centres to the median of the core pixels assigned to them, for reporting
    clusters = []
    n_ink = int(m.sum())
    face_n = int(face.sum())
    small_p = np.load(d2 / "paper_small.npz")["lab"]
    for k in range(len(centres)):
        mk = labels == k + 1
        nb = ndi.convolve(mk.astype(np.uint8), np.ones((3, 3), np.uint8), mode="constant") - mk
        iso = float((mk & (nb <= 1)).sum() / max(1, mk.sum()))
        ys, xs = np.nonzero(mk[::7, ::7])
        f = small_p.shape[0] / H
        pl = small_p[np.clip((ys * 7 * f).astype(int), 0, small_p.shape[0] - 1),
                     np.clip((xs * 7 * small_p.shape[1] / W).astype(int), 0, small_p.shape[1] - 1), 0]
        drop_k = float(np.median(pl - lab[ys * 7, xs * 7, 0])) if len(ys) else None
        sel = labels[cy[pick], cx[pick]] == k + 1
        med = np.median(S[sel], 0) if sel.any() else centres[k]
        cnt = int((labels == k + 1).sum())
        rgbc = C.lab_to_rgb(med)
        clusters.append(dict(id=k + 1, lab_mode=centres[k], lab_median=med,
                             rgb_hex="#%02x%02x%02x" % tuple(int(x) for x in rgbc),
                             chroma=float(np.hypot(med[1], med[2])), pixels=cnt,
                             share_of_ink=cnt / max(1, n_ink), share_of_face=cnt / max(1, face_n),
                             merged_peaks=len(list(groups.values())[k]),
                             isolated_share=iso, drop_below_paper=drop_k,
                             median_dE_to_centre=float(np.median(dist[labels == k + 1].astype(np.float32)))))
    clusters.sort(key=lambda c: -c["pixels"])
    # renumber by size
    remap = np.zeros(len(centres) + 1, np.uint8)
    for new, c in enumerate(clusters, 1):
        remap[c["id"]] = new
        c["id"] = new
    labels = remap[labels]
    np.save(step.dir / "labels.npy", labels)
    C.write_json(step.dir / "clusters.json", dict(label=ctx.label, n_colours=len(clusters), colours=clusters))
    for c in clusters:
        step.log(f"  colour {c['id']}: {c['rgb_hex']} Lab {np.round(c['lab_median'], 1).tolist()} "
                 f"{c['share_of_ink']:.1%} of ink, isolated {c['isolated_share']:.0%}, drop {c['drop_below_paper']:.0f}")
    step.result("n_colours", len(clusters))

    # check images
    sw = 60
    pal = Image.new("RGB", (520, sw * len(clusters) + 10), "white")
    d = ImageDraw.Draw(pal)
    for i, c in enumerate(clusters):
        d.rectangle([5, 5 + i * sw, 5 + sw - 8, 5 + i * sw + sw - 8], fill=c["rgb_hex"], outline="black")
        d.text((sw + 10, 10 + i * sw), f"{c['id']}: {c['rgb_hex']}  L {c['lab_median'][0]:.0f} "
               f"a {c['lab_median'][1]:.0f} b {c['lab_median'][2]:.0f}", fill="black")
        d.text((sw + 10, 28 + i * sw), f"{c['share_of_ink']:.1%} of ink, {c['share_of_face']:.2%} of face, "
               f"isolated {c['isolated_share']:.0%}, drop {c['drop_below_paper']:.0f}", fill="black")
    pal.save(step.dir / "palette.png")
    p = max(1, int(np.ceil(W / 2000)))
    hp, wp = H // p, W // p
    B = min(400, H, W)  # the kit used 400 px; a smaller sheet has no such block (same result on any larger sheet)
    for c in clusters:
        mk = labels == c["id"]
        pooled = mk[:hp * p, :wp * p].reshape(hp, p, wp, p).max((1, 3))
        ov = np.full((hp, wp, 3), 255, np.uint8)
        ov[~face[:hp * p:p, :wp * p:p]] = (225, 225, 225)
        ov[pooled] = tuple(int(c["rgb_hex"][i:i + 2], 16) for i in (1, 3, 5))
        Image.fromarray(ov).save(step.dir / f"colour_{c['id']}_overview.png")
        # sample: the 400 px block with the most core pixels of this colour
        cm = (mk & core)[:H // B * B, :W // B * B].reshape(H // B, B, W // B, B).sum((1, 3))
        bi = np.unravel_index(np.argmax(cm), cm.shape)
        r0, c0 = bi[0] * B, bi[1] * B
        pair = np.full((B, 2 * B + 10, 3), 255, np.uint8)
        pair[:, :B] = rgb[r0:r0 + B, c0:c0 + B]
        pair[:, B + 10:][mk[r0:r0 + B, c0:c0 + B]] = (0, 0, 0)
        Image.fromarray(pair).save(step.dir / f"colour_{c['id']}_sample.jpg", quality=90)
        c["sample_block"] = [int(c0), int(r0), int(c0 + B), int(r0 + B)]
    masks = [labels == c["id"] for c in clusters]
    grown = [ndi.binary_dilation(mk, np.ones((3, 3))) for mk in masks]
    for j, c in enumerate(clusters):
        c["touches"] = {str(clusters[i]["id"]): float((masks[j] & grown[i]).sum() / max(1, masks[j].sum()))
                        for i in range(len(clusters)) if i != j}
    C.write_json(step.dir / "clusters.json", dict(label=ctx.label, n_colours=len(clusters), colours=clusters))
    step.finish()

