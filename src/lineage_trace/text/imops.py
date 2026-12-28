"""Image operations of the text chain (research: experiments/preprocessing/imops.py, bodies unchanged).

`delines` paints long straight thin strokes (pipelines, borders, graticule) out with paper colour, which frees
lettering that sits on a line. It is the base of every page variant the OCR reads."""
import cv2
import numpy as np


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


def ink_mask(rgb, dL=18, chroma_t=25):
    """everything that is not paper: darker than the paper by dL (CIELAB L) or clearly coloured"""
    L, chroma, p = lab_parts(rgb)
    return (L < p[0] - dL) | (chroma > chroma_t)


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


def thin_mask(mask, max_width=9):
    """the part of an ink mask that is thin (lines, lettering): solid fills wider than max_width are dropped"""
    m = mask.astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max_width, max_width))
    thick = cv2.dilate(cv2.morphologyEx(m, cv2.MORPH_OPEN, k), np.ones((5, 5), np.uint8))
    return (m > 0) & (thick == 0)


def delines(rgb, length=45, grow=2, dL=22, max_width=9):
    """remove long straight thin strokes (pipelines, borders, graticule) so lettering that sits on them is freed.
    Line pixels are replaced by paper colour."""
    ink = ink_mask(rgb, dL=dL)
    lines = long_lines_mask(thin_mask(ink, max_width), length)
    lines = cv2.dilate(lines.astype(np.uint8), np.ones((2 * grow + 1, 2 * grow + 1), np.uint8)).astype(bool) & \
        cv2.dilate(ink.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    out = rgb.copy()
    out[lines] = paper_color(rgb).astype(np.uint8)
    return out
