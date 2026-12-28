"""Step 08: map type, sparse or dense, from the target's own ink.

Ported from the prompt kit v2h5 (`tools/prep/map_type.py`). run(ctx): per-ink table, decides only single-ink
maps; run(ctx, target=[1, 4, 5], shared=False): type for this target.

The type is a property of the map AND the target, not of the map alone: one ink on a sheet
can draw a network of hundreds of lines while another draws a few dozen. Neither the number of
colours nor the total amount of ink separates the two kinds: a map with a few target lines can
have as many line inks as a network map, and more line ink in all when its base map is printed
in dark hairlines. What separates them is how much line the target's ink draws once everything
that is not line is set aside. Which colours carry the target is read
from the legend, so that answer comes from the model (--target). --shared says that the
target's ink also draws other linework (boundaries, roads, rivers) that colour cannot tell
apart; a map with a single line ink is shared without asking.

1. Role of each colour (04), measured, not judged:
   - not_ink: not darker than the local paper (drop_below_paper <= 0);
   - speckle: most of its pixels have at most one same-colour neighbour (isolated_share >= 0.5);
   - edge: most of its pixels touch one darker colour (touches >= 0.75): the rim or core of
     that colour's strokes (a dark inner edge that the scanner gave a different hue);
   - light: lies on the mixing line between the paper and a darker colour (distance to the
     line below the colour's own spread): a light ink or a blend at stroke edges; colour cannot
     tell which (thin grey boundary lines can be both);
   - area: less than half of its stroke centres (ridge pixels, as in scales.py, on the whole ink
     mask) lie in ink components at least 2% of the short side long (screens, stipple, text);
   - line: everything else. Only line colours count as line inks.
2. Line length per ink: the ink's own mask, closed by one pixel; components shorter than 2% of
   the face's short side (letters, numbers, dashes) are set aside; then areas where it covers
   at least half of a block of 8 stroke widths are fills and are set aside (components first:
   a line ending in a pool stays one long component). The rest is thinned to a one-pixel
   centre line (Zhang-Suen) and cut at junctions; pieces shorter than 3 stroke widths that end
   freely are spurs of ragged edges and are dropped. Length = the remaining centre line, in
   units of the face's short side ("map heights"). Large title letters, frame and box lines in
   the same ink are counted too; they add a little.
3. Type, for the target colours T:
   - shared ink: sparse. A script cannot separate the target from the rest of its ink, so the
     model must place points on each target line and a script pulls them onto the ink.
   - otherwise, by the length of T's line: at most `sparse_max` map heights = sparse; at least
     `dense_min` = dense (a script traces T's ink, the model reviews); in between = unclear
     (general workflow). The bounds are a workload bound: the sparse workflow asks the model
     for about one point per 5% of the short side, so 5 map heights is about 100 points and
     10 about 200.

With a target, map_type.json also gives the target's centre-line pixels per 06_tiles tile
(target_line_px_per_tile; tiles without any are left out), so a model can choose where to look
without opening every tile.

Writes 08_type/: map_type.json, lines_<inks>.jpg (centre lines counted, over all ink), step.json.
"""
import csv

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from . import common as C

NEIGH = [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]  # N, NE, E, ..., NW


def _zs_table(sub):
    t = np.zeros(256, bool)
    for code in range(256):
        p = [(code >> i) & 1 for i in range(8)]
        n = sum(p)
        a = sum(p[i] == 0 and p[(i + 1) % 8] == 1 for i in range(8))
        N, _, E, _, S, _, Wd, _ = p
        side = (N * E * S == 0 and E * S * Wd == 0) if sub == 0 else (N * E * Wd == 0 and N * S * Wd == 0)
        t[code] = 2 <= n <= 6 and a == 1 and side
    return t


ZS = [_zs_table(0), _zs_table(1)]


def thin(mask, max_iter=200):
    """Zhang-Suen thinning, vectorised with a lookup table on the 8-neighbour code."""
    sk = mask.copy()
    h, w = sk.shape
    for _ in range(max_iter):
        changed = 0
        for sub in (0, 1):
            p = np.pad(sk, 1)
            code = np.zeros((h, w), np.uint8)
            for i, (dy, dx) in enumerate(NEIGH):
                code |= p[1 + dy:1 + dy + h, 1 + dx:1 + dx + w].astype(np.uint8) << i
            d = sk & ZS[sub][code]
            changed += int(d.sum())
            sk &= ~d
        if not changed:
            break
    return sk


def line_length(mask, width, short, fill_cov, min_comp, min_piece_w):
    """Centre line of mask after setting aside short components and fills. Returns
    (length in map heights, pieces, pieces with a free end, centre-line mask)."""
    m = ndi.binary_closing(mask, np.ones((3, 3)))
    # components first, fills second: a line ending in a pool is one long component, not a dash
    lab, n = ndi.label(m, np.ones((3, 3)))
    if n == 0:
        return 0.0, 0, 0, np.zeros_like(m)
    ext = np.zeros(n + 1)
    for i, s in enumerate(ndi.find_objects(lab), 1):
        ext[i] = max(s[0].stop - s[0].start, s[1].stop - s[1].start)
    m &= (ext >= min_comp)[lab]
    del lab
    B = max(8, 8 * width)
    H, W = m.shape
    hb, wb = H // B, W // B
    cov = m[:hb * B, :wb * B].reshape(hb, B, wb, B).mean((1, 3))
    fill = np.zeros_like(m)
    fill[:hb * B, :wb * B] = np.repeat(np.repeat(cov >= fill_cov, B, 0), B, 1)
    sk = thin(m & ~fill)
    nb = ndi.convolve(sk.astype(np.uint8), np.ones((3, 3), np.uint8), mode="constant") - sk
    jz = ndi.binary_dilation(sk & (nb >= 3), np.ones((3, 3)))
    pcs, npc = ndi.label(sk & ~jz, np.ones((3, 3)))
    plen = np.bincount(pcs.ravel(), minlength=npc + 1)
    has_end = np.zeros(npc + 1, bool)
    has_end[np.unique(pcs[sk & (nb == 1)])] = True
    good = ~has_end | (plen >= min_piece_w * width)  # only short pieces with a free end are spurs
    good[0] = False
    keep = good[pcs] | (jz & sk & ndi.binary_dilation(good[pcs], np.ones((3, 3))))
    return float(plen[good].sum() / short), int(good.sum()), int((good & has_end).sum()), keep


def long_shares(ink, labels, min_comp):
    """Per colour: share of its stroke centre pixels (ridge, as in scales.py) that lie in ink
    components at least min_comp long. Measured on the ink mask, where strokes are whole; a
    colour's own mask splits them at rims."""
    lab, n = ndi.label(ink, np.ones((3, 3)))
    objs = ndi.find_objects(lab)
    big, long_ = np.zeros(n + 1, bool), np.zeros(n + 1, bool)
    for i, s in enumerate(objs, 1):
        h, w = s[0].stop - s[0].start, s[1].stop - s[1].start
        big[i], long_[i] = h >= 3 and w >= 3, max(h, w) >= min_comp
    edt = ndi.distance_transform_edt(ink).astype(np.float32)
    ridge = ink & (edt >= ndi.maximum_filter(edt, size=3)) & big[lab]
    del edt
    K = int(labels.max()) + 1
    rk = labels[ridge].astype(np.int64)
    tot = np.bincount(rk, minlength=K)
    lng = np.bincount(rk, weights=long_[lab[ridge]], minlength=K)
    return {k: float(lng[k] / tot[k]) if tot[k] else 0.0 for k in range(1, K)}


def run(ctx, target=None, shared=False):
    """target: colour ids (04_colours) that carry the target, from the legend. shared: the target's ink also draws
    other linework that colour cannot separate."""
    step = C.Step(ctx, "08_type")
    for old in step.dir.glob("lines_*.jpg"):
        old.unlink()
    d4, d5 = C.step_dir(ctx, "04_colours"), C.step_dir(ctx, "05_scales")
    clusters = C.read_json(C.need(d4 / "clusters.json", "colours.py"))["colours"]
    prof = {p["id"]: p for p in C.read_json(C.need(d5 / "profile.json", "scales.py"))["colours"]}
    labels = np.load(d4 / "labels.npy")
    face = C.load_mask(C.step_dir(ctx, "03_frame") / "face.npz")
    paper = np.array(C.read_json(C.step_dir(ctx, "02_ink") / "step.json")["results"]["paper_lab_global"])
    ys, xs = np.nonzero(face[::4, ::4])
    y0, y1 = ys.min() * 4, min(face.shape[0], ys.max() * 4 + 4)
    x0, x1 = xs.min() * 4, min(face.shape[1], xs.max() * 4 + 4)
    labels = labels[y0:y1, x0:x1]
    ink = C.load_mask(C.step_dir(ctx, "02_ink") / "ink.npz")[y0:y1, x0:x1] & face[y0:y1, x0:x1]
    short = min(labels.shape)

    iso_max = step.param("speckle_isolated_share", 0.5, "R", "most pixels isolated = speckle")
    edge_min = step.param("edge_touch_share", 0.75, "R", "most pixels next to one darker colour = its edge")
    long_min = step.param("line_long_share", 0.5, "R", "most of the centre line in long components = line ink")
    fill_cov = step.param("fill_block_cover", 0.5, "R", "an ink covering half a block of 8 stroke widths is a fill there")
    min_comp = step.param("min_component_px", int(0.02 * short), "C",
                          "components shorter than 2% of the short side are letters, numbers or dashes")
    min_piece = step.param("min_piece_widths", 3, "R", "centre-line pieces shorter than 3 stroke widths are spurs")
    sparse_max = step.param("sparse_max_heights", 5.0, "C",
                            "workload: about 100 model points at one per 5% of the short side")
    dense_min = step.param("dense_min_heights", 10.0, "C", "workload: about 200 model points")

    # 1. roles
    lsh = long_shares(ink, labels, min_comp)
    del ink
    rows = []
    for c in clusters:
        k, p = c["id"], prof[c["id"]]
        lab_c = np.array(c["lab_median"])
        rec = dict(id=k, rgb_hex=c["rgb_hex"], lab=lab_c.round(1), chroma=c["chroma"],
                   share_of_ink=c["share_of_ink"], isolated_share=c["isolated_share"],
                   drop_below_paper=c["drop_below_paper"], width_modes=p["width_modes"],
                   text_height_modes=p["text_height_modes"], dash_pairs=p["dash_pairs"])
        darker = [d for d in clusters if d["lab_median"][0] < c["lab_median"][0]]
        touch = max([(c["touches"].get(str(d["id"]), 0.0), d["id"]) for d in darker], default=(0.0, None))
        mix = None
        for d in darker:
            v = np.array(d["lab_median"]) - paper
            t = float((lab_c - paper) @ v / (v @ v))
            perp = float(np.linalg.norm(lab_c - (paper + t * v)))
            if 0 < t < 1 and (mix is None or perp < mix[2]):
                mix = (d["id"], t, perp)
        rec["long_share"] = lsh.get(k, 0.0)
        rec["touch_darker"] = dict(id=touch[1], share=touch[0])
        rec["mix_of_paper_and"] = None if mix is None else dict(id=mix[0], t=mix[1], distance=mix[2],
                                                                 own_spread=c["median_dE_to_centre"])
        if c["drop_below_paper"] is None or c["drop_below_paper"] <= 0:
            role, why = "not_ink", f"not darker than the paper (drop {c['drop_below_paper']:.0f})"
        elif c["isolated_share"] >= iso_max:
            role, why = "speckle", f"{c['isolated_share']:.0%} of pixels isolated"
        elif touch[0] >= edge_min:
            role, why = "edge", f"{touch[0]:.0%} of pixels touch darker colour {touch[1]}"
        elif mix is not None and mix[2] < c["median_dE_to_centre"]:
            role, why = "light", (f"on the mixing line of paper and colour {mix[0]} (distance {mix[2]:.0f} "
                                  f"< own spread {c['median_dE_to_centre']:.0f}): light ink or blend")
        else:
            role, why = None, ""
        rec["role"], rec["role_why"] = role, why
        rows.append(rec)

    # 2. line length per ink (and the long-component share that separates line from area)
    sw_all = {k: max(prof[k]["width_modes"] or [1]) for k in prof}
    lines_img, cache = {}, {}
    for rec in rows:
        if rec["role"] in ("not_ink", "speckle", "edge"):
            continue
        k = rec["id"]
        mk = labels == k
        ln, pcs, ends, keep = line_length(mk, sw_all[k], short, fill_cov, min_comp, min_piece)
        cache[(k,)] = (ln, pcs, ends, keep)
        rec["line_heights"], rec["pieces"], rec["pieces_with_end"] = ln, pcs, ends
        if rec["role"] is None:
            if rec["long_share"] < long_min:
                rec["role"], rec["role_why"] = "area", f"only {rec['long_share']:.0%} of its stroke centres in long ink components"
            else:
                rec["role"], rec["role_why"] = "line", f"{rec['long_share']:.0%} of its stroke centres in long ink components"
        lines_img[k] = keep
        step.log(f"  colour {k} {rec['rgb_hex']}: {rec['role']} ({rec['role_why']}); "
                 f"{ln:.1f} map heights, {pcs} pieces")
    for rec in rows:
        if rec["role"] in ("not_ink", "speckle", "edge"):
            step.log(f"  colour {rec['id']} {rec['rgb_hex']}: {rec['role']} ({rec['role_why']})")

    line_inks = [r["id"] for r in rows if r["role"] == "line"]

    def decide(T, shared, why_shared):
        if shared:
            return "sparse", f"the target's ink is shared with other linework ({why_shared}): the model must point at each line"
        key = tuple(sorted(T))
        if key not in cache:
            cache[key] = line_length(np.isin(labels, T), max(sw_all[k] for k in T), short, fill_cov,
                                     min_comp, min_piece)
            lines_img[key] = cache[key][3]
        ln, pcs, ends, keep = cache[key]
        if ln <= sparse_max:
            t = "sparse"
        elif ln >= dense_min:
            t = "dense"
        else:
            t = "unclear"
        return t, f"target ink draws {ln:.1f} map heights of line ({pcs} pieces); sparse <= {sparse_max}, dense >= {dense_min}"

    out = dict(label=ctx.label, face_short_side_px=short, colours=rows, line_inks=line_inks)
    # what the type would be for each line ink taken alone (not shared)
    single = len(line_inks) == 1
    out["if_target_alone"] = {str(k): decide([k], single and k in line_inks, "the only line ink")[0] for k in line_inks + [r["id"] for r in rows if r["role"] == "light"]}

    if target:
        T = [int(x) for x in target]
        bad = [k for k in T if k not in prof]
        if bad:
            raise ValueError(f"unknown colour ids {bad}")
        given_shared = shared
        shared = given_shared or (len(line_inks) == 1 and set(T) <= set(line_inks))
        why_shared = "given by --shared" if given_shared else "the only line ink"
        t, why = decide(T, shared, why_shared)
        out.update(target=T, target_source="--target", shared=shared, type=t, why=why)
    elif len(line_inks) == 1:
        t, why = decide(line_inks, True, "the only line ink")
        out.update(target=line_inks, target_source="the only line ink", shared=True, type=t, why=why)
    else:
        out.update(target=None, shared=None, type=None,
                   why=f"{len(line_inks)} line inks: which carry the target is read from the legend; "
                       f"rerun with --target <ids> [--shared]")
    step.log(f"type: {out['type']} ({out['why']})")
    if out["target"]:
        # target centre line per tile (06_tiles): where the target's own line ink lies, so a
        # model need not open tiles to find it. A shared ink counts all of its linework.
        T = out["target"]
        key = tuple(sorted(T))
        tk = cache[key][3] if key in cache else np.logical_or.reduce([lines_img[k] for k in T if k in lines_img])
        tiles = {}
        for row in csv.DictReader(open(C.step_dir(ctx, "06_tiles") / "crops.csv")):
            if row["purpose"] != "tile":
                continue
            c0, r0, c1, r1 = (int(row[f]) for f in ("col0", "row0", "col1", "row1"))
            n = int(tk[max(0, r0 - y0):max(0, r1 - y0), max(0, c0 - x0):max(0, c1 - x0)].sum())
            if n:
                tiles[row["name"]] = n
        out["target_line_px_per_tile"] = tiles
        step.log(f"  target line in {len(tiles)} tiles")
    C.write_json(step.dir / "map_type.json", out)
    step.result("line_inks", line_inks)
    step.result("type", out["type"])

    # check image: counted centre lines of each line ink (and of the target), over all ink in grey
    p = max(1, int(np.ceil(labels.shape[1] / 2000)))
    hp, wp = labels.shape[0] // p, labels.shape[1] // p

    def pool(m):
        return m[:hp * p, :wp * p].reshape(hp, p, wp, p).max((1, 3))
    base = np.full((hp, wp, 3), 255, np.uint8)
    base[pool(labels > 0)] = (210, 210, 210)
    hexes = {r["id"]: r["rgb_hex"] for r in rows}
    for key, keep in lines_img.items():
        ks = list(key) if isinstance(key, tuple) else [key]
        img = base.copy()
        col = tuple(int(hexes[ks[0]][i:i + 2], 16) for i in (1, 3, 5)) if len(ks) == 1 else (0, 0, 0)
        img[ndi.binary_dilation(pool(keep))] = col
        Image.fromarray(img).save(step.dir / f"lines_{'-'.join(map(str, ks))}.jpg", quality=85)
    step.finish()

