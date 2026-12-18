"""Ink mask: which pixels of a scanned map are drawn linework.

Colour-aware and local: a pixel is ink when it is clearly darker than the paper around it, or carries solid colour.
Printing screens (dot tints), colour fills and lettering are not linework and are taken out; thick blobs where several
lines meet are kept. Sheets with printing screens (the FPC maps) use the screen-aware mask `ink_lines_v3`, sheets
without (the Kentucky maps) the plainer `ink_lines_v2`; `has_screens` decides, `line_scale` measures the line width.

Background and measurements: experiments/preprocessing/README.md.
"""
import numpy as np, cv2
from skimage.morphology import skeletonize


def remove_small(mask, min_size, connectivity=1):
    """drop connected components smaller than min_size px (connectivity 1 = 4-neighbours, 2 = 8-neighbours)"""
    m = np.ascontiguousarray(mask, np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=4 if connectivity == 1 else 8)
    keep = stats[:, cv2.CC_STAT_AREA] >= min_size
    keep[0] = False
    return keep[lab]


def paper_color(rgb):
    """dominant bright colour of the sheet (median of the brightest 60 % of pixels)"""
    g = rgb.reshape(-1, 3)[::7]
    v = g.max(1)
    return np.median(g[v >= np.percentile(v, 40)], axis=0)


def lab_parts(rgb):
    """L, colourfulness, paper Lab. Colourfulness = distance (a, b) from the paper-to-black mixing line, so that
    neutral ink of any darkness on tinted paper scores ~0 and red / orange / green ink scores high."""
    lab = cv2.cvtColor(rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    p = cv2.cvtColor(np.float32([[paper_color(rgb) / 255.0]]), cv2.COLOR_RGB2LAB)[0, 0]
    L = lab[..., 0]
    f = np.clip(L / max(p[0], 1), 0, 1.2)
    chroma = np.hypot(lab[..., 1] - p[1] * f, lab[..., 2] - p[2] * f)
    return L, chroma, p


def long_lines_mask(mask, length=45, n_angles=16, width=1):
    """pixels of `mask` that belong to straight strokes at least `length` px long (directional openings)"""
    m = mask.astype(np.uint8)
    out = np.zeros_like(m)
    for i in range(n_angles):
        a = np.pi * i / n_angles
        k = np.zeros((length, length), np.uint8)
        c = length // 2
        dx, dy = np.cos(a) * c, np.sin(a) * c
        cv2.line(k, (int(round(c - dx)), int(round(c - dy))), (int(round(c + dx)), int(round(c + dy))), 1, width)
        out |= cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    return out.astype(bool)


def solid_color(rgb, chroma_t=26, blur=2.0):
    """coloured LINE ink (red / orange / green strokes) but not printing screens: colourfulness must stay high after blurring,
    which a dot pattern does not survive"""
    L, ch, p = lab_parts(cv2.GaussianBlur(rgb, (0, 0), 0.6))
    return (ch > chroma_t) & (cv2.GaussianBlur(ch, (0, 0), blur) > chroma_t)


def tint_zone(ch, thr=18, min_width=25, grow=7):
    """areas printed in a colour tint (fields, water, neighbouring countries): colourful over a region much wider than a line"""
    c = (cv2.GaussianBlur(ch, (0, 0), 3) > thr).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (min_width, min_width))
    z = cv2.morphologyEx(c, cv2.MORPH_OPEN, k)
    return cv2.dilate(z, np.ones((grow, grow), np.uint8)).astype(bool)


def ink(rgb, dL=22, chroma_t=26, color=True, grey=False, local=True, bg_k=25, strict_tint=False, very_dark=45):
    """ink mask. Dark ink = darker than the LOCAL background by dL (background = grey-closing of lightness, so a line on
    a tinted field is judged against the tint, and the tint itself or a big dark pool is not ink); plus solid coloured
    strokes outside tinted areas; plus (grey=True) faint neutral grey linework."""
    sm = cv2.GaussianBlur(rgb, (0, 0), 0.6)
    L, ch, p = lab_parts(sm)
    if local:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (bg_k, bg_k))
        bg = cv2.GaussianBlur(cv2.morphologyEx(L, cv2.MORPH_CLOSE, k), (0, 0), 3)
        m = (bg - L) > dL
    else:
        m = L < p[0] - dL
    if strict_tint:   # on a printing screen every dot is 'darker than its surroundings': there only truly black ink counts
        m &= ~tint_zone(ch) | (L < p[0] - very_dark)
    if color:
        m |= solid_color(rgb, chroma_t) & ~tint_zone(ch)
    if grey:
        L2, c2, p2 = lab_parts(cv2.GaussianBlur(rgb, (0, 0), 1.2))
        if local:
            bg2 = cv2.GaussianBlur(cv2.morphologyEx(L2, cv2.MORPH_CLOSE, k), (0, 0), 3)
            g = ((bg2 - L2) > 7) & (c2 < 11)
        else:
            g = (L2 < p2[0] - 7) & (c2 < 11)
        g &= ~cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        m |= remove_small(g, 40)
    return m


def drop_fills_keep_hubs(mask, max_width=11, grow=9, min_arms=3, max_hub_area=6000):
    """like drop_fills, but a thick blob that at least `min_arms` lines run into is a junction of lines drawn on top of
    each other (a hub), not a filled area, and is kept. Without this, every busy junction is cut out of the network."""
    m = mask.astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max_width, max_width))
    thick = remove_small(cv2.morphologyEx(m, cv2.MORPH_OPEN, k).astype(bool), max_width * max_width * 2)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(thick.astype(np.uint8), connectivity=8)
    zone = np.zeros(mask.shape, bool)
    kg, kr = np.ones((grow, grow), np.uint8), np.ones((grow + 8, grow + 8), np.uint8)
    H, W = mask.shape
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        x0, y0, x1, y1 = max(x - grow - 6, 0), max(y - grow - 6, 0), min(x + w + grow + 6, W), min(y + h + grow + 6, H)
        blob = (lab[y0:y1, x0:x1] == i).astype(np.uint8)
        inner = cv2.dilate(blob, kg)
        ring = (cv2.dilate(blob, kr) > 0) & (inner == 0)
        arms = cv2.connectedComponents((ring & mask[y0:y1, x0:x1]).astype(np.uint8), connectivity=8)[0] - 1
        keep = arms >= min_arms and area <= max_hub_area
        if arms >= min_arms and not keep:         # big, but only a few lines wide: a long run of lines drawn touching
            keep = 2 * cv2.distanceTransform(blob, cv2.DIST_L2, 5).max() <= 2.8 * max_width
        if not keep:
            zone[y0:y1, x0:x1] |= inner > 0
    return mask & ~zone


def ink_lines_v2(rgb, dL=22, chroma_t=26, max_width=11, min_cc=20, grey=True, close=3):
    """ink_lines with hubs kept (see drop_fills_keep_hubs)"""
    m = remove_small(ink(rgb, dL, chroma_t, True, grey, True, strict_tint=True), min_cc)
    m = drop_fills_keep_hubs(m, max_width)
    if close:
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((close, close), np.uint8)).astype(bool)
    return m


def _blocks(rgb, size=1200):
    """a few blocks spread over the sheet (whole image if it is small)"""
    h, w = rgb.shape[:2]
    if h <= 2 * size or w <= 2 * size:
        return [np.ascontiguousarray(rgb)]
    return [np.ascontiguousarray(rgb[int(h * fy) - size // 2:int(h * fy) + size // 2, int(w * fx) - size // 2:int(w * fx) + size // 2])
            for fy, fx in ((0.35, 0.3), (0.35, 0.5), (0.35, 0.7), (0.55, 0.4), (0.55, 0.6))]


def has_screens(rgb, per_mpx=1500):
    """does the sheet use printing screens (dot patterns for tints)? Counts dot-sized coloured specks per megapixel.
    FPC 1953 / 1955: tens of thousands; Kentucky 1919 (black only) and 1924 (solid colour fills): a few hundred."""
    n = area = 0
    for b in _blocks(rgb):
        L, ch, p = lab_parts(cv2.GaussianBlur(b, (0, 0), 0.4))
        k, lab, stats, _ = cv2.connectedComponentsWithStats(((ch > 26) & (L > p[0] - 45)).astype(np.uint8), connectivity=4)
        a = stats[1:, cv2.CC_STAT_AREA]
        n += int(((a >= 3) & (a <= 25)).sum()); area += b.shape[0] * b.shape[1]
    return n / (area / 1e6) > per_mpx


def line_scale(rgb, raw=False):
    """nominal width (px) of the black linework: median width of very dark strokes at least 1.5 px wide, measured on
    their skeleton, clipped to 3..6"""
    wd = []
    for b in _blocks(rgb):
        L, ch, p = lab_parts(cv2.GaussianBlur(b, (0, 0), 0.6))
        K = L < p[0] - 45
        w = 2 * cv2.distanceTransform(K.astype(np.uint8), cv2.DIST_L2, 5)[skeletonize(K)] - 1
        wd.append(w[w >= 1.5])
    wd = np.concatenate(wd)
    w0 = float(np.median(wd)) if len(wd) > 200 else 5.0
    return w0 if raw else float(np.clip(w0, 3, 6))


def colour_strokes(rgb, chroma_t=26, sigma=0.6, min_core=14):
    """coloured LINE ink without printing screens, for any patch size: a drawn stroke has a continuous core that is
    coloured right through (2 x 2 erosion of colourfulness), a screen dot only has an isolated speck of core"""
    L, ch, p = lab_parts(cv2.GaussianBlur(rgb, (0, 0), sigma))
    core = cv2.erode(ch, np.ones((2, 2), np.uint8)) > chroma_t
    core = remove_small(core, min_core, connectivity=2)
    return (ch > chroma_t) & (cv2.dilate(core.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)


def ink_lines_v3(rgb, scale=None, dL=22, chroma_t=26, min_cc=20, grey=True, colour_cut=30, very_dark=45, strict_dark=60,
                 split=True, return_parts=False, screen_t=12, screens=None):
    """ink_lines_v2 made aware of line width and of printing screens between lines:
    - on a printing screen or tint (colour all around, however narrow the patch) only truly black pixels are ink: the
      dots in the gaps between packed lines used to bridge them into a mesh wherever the tint-zone test failed;
    - sizes follow the nominal line width `scale` (fill / hub width, closing only for thick linework);
    - where strokes are wider than a line (lines merged), only truly black pixels are kept, which re-opens faint seams."""
    if scale is None or screens is False:
        if screens is False or (screens is None and not has_screens(rgb)):   # no dot screens (Kentucky 1919 / 1924): nothing for v3 to fix, v2 scores better there
            m = ink_lines_v2(rgb, dL, chroma_t, 11, min_cc, grey)
            return (m, 5.0, 11) if return_parts else m
        scale = scale or line_scale(rgb)
    max_width = int(round(2.2 * scale)) | 1
    sm = cv2.GaussianBlur(rgb, (0, 0), 0.6 if scale >= 4.5 else 0.4)
    L, ch, p = lab_parts(sm)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    bg = cv2.GaussianBlur(cv2.morphologyEx(L, cv2.MORPH_CLOSE, k), (0, 0), 3)
    black = (L < p[0] - very_dark) & ((ch < colour_cut) | (L < 15))     # dark green / dark red tints are not black ink
    screen = cv2.GaussianBlur(ch, (0, 0), 2.0) > screen_t          # colour all around: a tint or a dot screen
    dark = ((bg - L) > dL) & (black | ((ch < colour_cut) & ~screen))
    dark &= ~tint_zone(ch) | black
    col = colour_strokes(rgb, chroma_t, 0.6 if scale >= 4.5 else 0.4) & ~tint_zone(ch)
    m = dark | col
    if split:
        ko = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max_width, max_width))
        thick = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, ko)
        zone = cv2.dilate(thick, np.ones((max_width, max_width), np.uint8)).astype(bool)
        m &= ~zone | ((L < p[0] - strict_dark) & black) | col
    if grey:
        L2, c2, p2 = lab_parts(cv2.GaussianBlur(rgb, (0, 0), 1.2))
        bg2 = cv2.GaussianBlur(cv2.morphologyEx(L2, cv2.MORPH_CLOSE, k), (0, 0), 3)
        g = ((bg2 - L2) > 7) & (c2 < 11) & ~cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        m |= remove_small(g, 40)
    m = remove_small(m, min_cc)
    m = drop_fills_keep_hubs(m, max_width, grow=max(5, max_width - 2), max_hub_area=6000)
    if scale >= 4.5:
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)).astype(bool)
    return (m, scale, max_width) if return_parts else m


def remove_text(mask, polys, keep_len=51, grow=2, max_w=200):
    """drop mask pixels inside OCR text boxes, except long straight strokes (a line running through a label)"""
    t = np.zeros(mask.shape, np.uint8)
    for q in polys:
        if max(np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[3] - q[0])) <= max_w:
            cv2.fillPoly(t, [q.astype(np.int32)], 1)
    if grow:
        t = cv2.dilate(t, np.ones((2 * grow + 1, 2 * grow + 1), np.uint8))
    keep = long_lines_mask(mask, keep_len, n_angles=48)
    return mask & ~((t > 0) & ~keep)
