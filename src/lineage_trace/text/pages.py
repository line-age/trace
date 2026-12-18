"""Page variants the OCR reads (research: text4ops.py, fastocr.sources, ocrbench.rotate_img; bodies unchanged).

  dl     long straight lines painted out (imops.delines)
  bk     black ink only (colour, tints and dot screens painted out), then lines painted out   - sheets with screens
  red / green / orange   one ink colour drawn black on white                                 - sheets with coloured ink
The squeezed page ('sq') and the turned pages are made from these inside the OCR pass (ocr.run_specs)."""
import cv2
import numpy as np

from . import imops


def blackink(rgb, chroma_t=18, dark_L=35, screen=True):
    """keep neutral dark ink only. Dot screens (green / red halftone) are coloured at pixel level but the dots
    themselves can be dark; a dot is removed when its 7x7 neighbourhood is coloured on average."""
    L, chroma, p = imops.lab_parts(rgb)
    col = chroma > chroma_t
    if screen:
        sm = cv2.blur(chroma, (7, 7))
        col |= (sm > chroma_t * 0.8) & (L > 15)
    col &= ~((L < dark_L) & (chroma < chroma_t * 1.5))   # truly black stays
    out = rgb.copy()
    out[col] = imops.paper_color(rgb).astype(np.uint8)
    return out


def colorlayer(rgb, hue='green', chroma_t=25):
    """one ink colour (by Lab hue angle relative to paper) drawn black on white; everything else white"""
    lab = cv2.cvtColor(rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    L, chroma, p = imops.lab_parts(rgb)
    a, b = lab[..., 1], lab[..., 2]
    ang = np.degrees(np.arctan2(b, a)) % 360
    rng = dict(red=(330, 40), orange=(40, 80), green=(100, 200), blue=(200, 300))[hue]
    sel = (ang >= rng[0]) & (ang < rng[1]) if rng[0] < rng[1] else (ang >= rng[0]) | (ang < rng[1])
    v = np.where(sel, np.clip(255 - (chroma - chroma_t / 2) * (255.0 / 45), 0, 255), 255).astype(np.uint8)
    return cv2.merge([v, v, v])


def rotate_img(img, angle, fill):
    """rotate ccw by angle (deg) on an enlarged canvas; returns image and 2x3 matrix (orig -> rotated coords)"""
    h, w = img.shape[:2]
    if angle % 360 == 0:
        return img, np.float32([[1, 0, 0], [0, 1, 0]])
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    W, H = int(round(w * cos + h * sin)), int(round(w * sin + h * cos))
    M[0, 2] += W / 2 - w / 2
    M[1, 2] += H / 2 - h / 2
    out = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT,
                         borderValue=tuple(int(v) for v in fill))
    return out, M.astype(np.float32)


def turned(img, ang):
    """page turned ccw by ang; 90 / 180 / 270 without resampling. Returns image and 2x3 matrix original -> turned"""
    return rotate_img(img, ang, imops.paper_color(img))


def sources(img_rgb, need):
    out = {}
    if 'dl' in need or 'bk' in need or 'sq' in need:
        out['dl'] = imops.delines(img_rgb, length=31)
    if 'bk' in need:
        out['bk'] = imops.delines(blackink(img_rgb), length=31)
    for h in ('red', 'green', 'orange'):
        if h in need:
            out[h] = colorlayer(img_rgb, hue=h)
    return out
