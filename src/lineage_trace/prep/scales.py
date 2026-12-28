"""Step 05: scales of the printed symbols, per colour.

Ported from the prompt kit v2h5 (`tools/prep/scales.py`): reads the run's `prep/` folder (`common.Ctx`).

Measured on the ink mask (02), not on each colour's mask: the colour labels split one stroke
into a clipped core and a rim of another colour, which halves the widths. Each measurement is
then given the colour (04) found at the stroke's centre or, for a component, its majority colour.

1. Stroke widths. Inside the ink, the distance to the nearest paper pixel peaks on the stroke's
   centre line. At those ridge pixels (3x3 local maxima of the distance), width = 2 x distance - 1
   (exact for odd widths, one less for even ones). Ridge pixels of components smaller than 3x3
   are scan speckle and left out. Per colour: the width histogram and its modes (local maxima
   holding at least 15% of the tallest bin). Solid fills show as a tail of large widths
   (wide_share); halftone and stipple as widths of 1-2 with a high isolated share (04).
2. Text height. Components whose height is at least 3 stroke widths and whose aspect (long side
   / short side) is at most 3 are letter candidates. Text height = the modes of their heights.
   Not reported when fewer than 50 candidates.
3. Dashes. Elongated components (PCA length at least 3 widths; mean thickness = area / length,
   at most 2 widths + 1) are dash candidates. (The PCA extent across the dash is not used: scan
   speckle stuck to an edge inflates it.) Two dashes are a pair when they are collinear (|cos| >= 0.96 between both
   axes and the joining line), of similar length (ratio <= 1.35) and the gap between their ends
   is at most a dash length. Per colour: the number of pairs and the modes of dash length and gap.
   Many pairs with one sharp mode = a dashed style in this colour.

Misregistration between colours and halftone periods are not measured yet.

Writes 05_scales/: profile.json, step.json. (The kit also drew widths.png with matplotlib; left out here,
profile.json holds the same width histograms.)
"""

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from . import common as C


def modes(hist, min_rel, sigma=0.7):
    h = np.asarray(hist, float)
    if h.max() <= 0:
        return []
    hs = C.smooth1d(h, sigma)
    out = []
    for i in range(len(hs)):
        left = hs[i - 1] if i > 0 else -1
        right = hs[i + 1] if i + 1 < len(hs) else -1
        if hs[i] >= left and hs[i] > right and hs[i] >= min_rel * hs.max():
            out.append(i)
    return out


def run(ctx):
    step = C.Step(ctx, "05_scales")
    d4 = C.step_dir(ctx, "04_colours")
    labels = np.load(C.need(d4 / "labels.npy", "colours.py"))
    clusters = C.read_json(d4 / "clusters.json")["colours"]
    H, W = labels.shape
    min_rel = step.param("mode_min_rel", 0.15, "R", "a mode holds at least this share of the tallest bin")
    maxw = step.param("width_hist_max", 40, "C", "widths above this go in the last bin")
    text_min_n = step.param("text_min_candidates", 50, "R", "fewer letter candidates: no text height")
    cos_min = step.param("dash_cos_min", 0.96, "R", "collinearity of two dashes (about 16 degrees)")
    len_ratio = step.param("dash_len_ratio", 1.35, "R", "two dashes of one style differ in length by at most this")
    max_comp = step.param("max_symbol_px", int(0.02 * min(H, W)), "C",
                          "components longer than 2% of the shorter side are not letters or dashes")

    ink = C.load_mask(C.need(C.step_dir(ctx, "02_ink") / "ink.npz", "ink.py"))
    face = C.load_mask(C.step_dir(ctx, "03_frame") / "face.npz")
    ink &= face
    lab, n = ndi.label(ink, structure=np.ones((3, 3)))
    objs = ndi.find_objects(lab)
    big = np.zeros(n + 1, bool)
    for i, s in enumerate(objs, 1):
        big[i] = (s[0].stop - s[0].start) >= 3 and (s[1].stop - s[1].start) >= 3
    edt = ndi.distance_transform_edt(ink).astype(np.float32)
    ridge = ink & (edt >= ndi.maximum_filter(edt, size=3)) & big[lab]
    rw = np.clip(np.round(2 * edt[ridge] - 1), 1, maxw).astype(int)
    rk = labels[ridge]
    del edt
    # majority colour per component
    flat = lab[ink].astype(np.int64)
    kk = labels[ink].astype(np.int64)
    K = int(labels.max()) + 1
    counts = np.bincount(flat * K + kk, minlength=(n + 1) * K).reshape(n + 1, K)
    counts[:, 0] = 0
    major = counts.argmax(1)
    del flat, kk, counts

    prof = dict(label=ctx.label, colours=[])
    for c in clusters:
        k = c["id"]
        wh = np.bincount(rw[rk == k], minlength=maxw + 1)[1:maxw + 1]
        wm = [i + 1 for i in modes(wh, min_rel)]
        stroke = max(wm) if wm else 1
        top = max(wm) if wm else 1
        rec = dict(id=k, rgb_hex=c["rgb_hex"], pixels=c["pixels"], isolated_share=c.get("isolated_share"),
                   ridge_pixels=int(wh.sum()), width_hist=wh.tolist(), width_modes=wm,
                   wide_share=float(wh[2 * top:].sum() / max(1, wh.sum())))
        # letters and dashes among this colour's components
        heights, dashes = [], []
        for i in np.nonzero(major == k)[0]:
            s = objs[i - 1]
            h, wd = s[0].stop - s[0].start, s[1].stop - s[1].start
            if max(h, wd) > max_comp or max(h, wd) < 3 * stroke:
                continue
            if h >= 3 * stroke and max(h, wd) / max(1, min(h, wd)) <= 3:
                heights.append(h)
            yy, xx = np.nonzero(lab[s] == i)
            if len(yy) < 3:
                continue
            P = np.c_[xx + s[1].start, yy + s[0].start].astype(float)
            mu = P.mean(0)
            _, sv, Vt = np.linalg.svd(P - mu, full_matrices=False)
            Q = (P - mu) @ Vt.T
            ln = np.ptp(Q[:, 0]) + 1
            th = len(yy) / ln  # mean thickness: robust to speckle stuck to the edge
            if ln >= 3 * max(th, stroke) and th <= 2 * stroke + 1:
                dashes.append((mu, Vt[0], ln))
        if len(heights) >= text_min_n:
            hh = np.bincount(heights)
            hm = modes(hh, min_rel)
            rec["text_height_modes"] = hm
            rec["letter_candidates"] = len(heights)
        else:
            rec["text_height_modes"] = None
            rec["letter_candidates"] = len(heights)

        pairs_len, pairs_gap = [], []
        if len(dashes) >= 2:
            cen = np.array([d[0] for d in dashes])
            ax = np.array([d[1] for d in dashes])
            ln = np.array([d[2] for d in dashes])
            tree = cKDTree(cen)
            for a, b in tree.query_pairs(r=3 * ln.max()):
                la, lb = ln[a], ln[b]
                if max(la, lb) / min(la, lb) > len_ratio:
                    continue
                v = cen[b] - cen[a]
                dist = np.linalg.norm(v)
                if dist == 0:
                    continue
                u = v / dist
                if abs(ax[a] @ ax[b]) < cos_min or abs(u @ ax[a]) < cos_min or abs(u @ ax[b]) < cos_min:
                    continue
                gap = dist - (la + lb) / 2
                if gap <= 0 or gap > max(la, lb):
                    continue
                pairs_len.append((la + lb) / 2)
                pairs_gap.append(gap)
        rec["dash_pairs"] = len(pairs_len)
        if len(pairs_len) >= text_min_n:
            lh = np.bincount(np.round(pairs_len).astype(int))
            gh = np.bincount(np.round(pairs_gap).astype(int))
            # dash lengths scatter more than widths (curved, broken, overlapping dashes): smooth by 2 px
            rec["dash_length_modes"] = modes(lh, min_rel, 2.0)
            rec["dash_gap_modes"] = modes(gh, min_rel, 2.0)
        else:
            rec["dash_length_modes"] = rec["dash_gap_modes"] = None
        prof["colours"].append(rec)
        step.log(f"  colour {k} {c['rgb_hex']}: widths {wm}, wide {rec['wide_share']:.0%}, text "
                 f"{rec['text_height_modes']} ({len(heights)} cand.), dashes {rec['dash_pairs']} pairs "
                 f"len {rec['dash_length_modes']} gap {rec['dash_gap_modes']}")
    C.write_json(step.dir / "profile.json", prof)

    step.result("colours", len(prof["colours"]))
    step.finish()

