"""Shared helpers for the preparation steps (prompt kit v2h5, `tools/prep/common.py`).

Each step reads earlier steps' outputs from `<run>/prep/<NN_step>/` and writes only into its own folder, with a
`step.json`: its parameters, each tagged with where the value comes from, and what it measured.

Tags:
  M  measured on this sheet at run time
  L  from the legend
  R  a relative tolerance or statistical choice, the same for any sheet
  S  a fixed value that fits one sheet only (a debt: should become M)
  C  a compute bound: limits search or output size, not the answer

Conventions: pixel space of the input image (x = column, y = row); offsets are printed - reference, +x east,
+y south; lon/lat only on output.

Changed from the kit, nothing else: the map and the output folder come from a `Ctx` instead of maps.json and
$PREP_OUT; the image is read with rasterio (through `raster.load_map`, which the other nodes share) instead of
GDAL; the log goes to `prep/log.md` only, not to stdout; a missing input raises instead of exiting.
"""
from __future__ import annotations

import datetime
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..raster import load_map

STEPS = ["01_inputs", "02_ink", "03_frame", "04_colours", "05_scales", "06_tiles", "07_offset", "08_type", "09_summary"]


@dataclass
class Ctx:
    """one map's preparation: its label (the run id), the image, and the prep folder of the run"""
    label: str
    map: str
    root: Path
    date: int | None = None          # the map's date as yyyymmdd, if known (filters dated support files)
    support: dict | None = None      # name -> path of support files (states, counties); phase 3


def step_dir(ctx: Ctx, step: str, create: bool = False) -> Path:
    d = Path(ctx.root) / step
    if create:
        d.mkdir(parents=True, exist_ok=True)
    return d


def read_rgb(path) -> np.ndarray:
    """H x W x 3 uint8. Shared with the other nodes (one decoded image per process); treat as read-only."""
    return load_map(path).rgb


# ---------------------------------------------------------------- colour

def rgb_to_lab(rgb, chunk_rows=512):
    """sRGB uint8 (H x W x 3) to CIELAB (D65), float32, in row chunks to bound memory."""
    H, W = rgb.shape[:2]
    out = np.empty((H, W, 3), np.float32)
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]], np.float32)
    white = np.array([0.95047, 1.0, 1.08883], np.float32)
    lut = np.arange(256, dtype=np.float32) / 255.0
    lut = np.where(lut > 0.04045, ((lut + 0.055) / 1.055) ** 2.4, lut / 12.92).astype(np.float32)
    for r0 in range(0, H, chunk_rows):
        c = lut[rgb[r0:r0 + chunk_rows]]
        xyz = (c @ M.T) / white
        f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
        out[r0:r0 + chunk_rows, :, 0] = 116 * f[..., 1] - 16
        out[r0:r0 + chunk_rows, :, 1] = 500 * (f[..., 0] - f[..., 1])
        out[r0:r0 + chunk_rows, :, 2] = 200 * (f[..., 1] - f[..., 2])
    return out


def lab_to_rgb(lab):
    """CIELAB (... x 3) to sRGB uint8, for drawing swatches."""
    lab = np.asarray(lab, float)
    fy = (lab[..., 0] + 16) / 116
    fx = fy + lab[..., 1] / 500
    fz = fy - lab[..., 2] / 200
    f = np.stack([fx, fy, fz], -1)
    xyz = np.where(f ** 3 > 0.008856, f ** 3, (f - 16 / 116) / 7.787) * np.array([0.95047, 1.0, 1.08883])
    Minv = np.linalg.inv(np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]]))
    c = xyz @ Minv.T
    c = np.where(c > 0.0031308, 1.055 * np.clip(c, 0, None) ** (1 / 2.4) - 0.055, 12.92 * c)
    return np.clip(np.round(c * 255), 0, 255).astype(np.uint8)


def paper_rows(small, r0, r1, H, W):
    """Local paper colour (Lab) for rows r0:r1 at full resolution, bilinear from the coarse grid."""
    from scipy import ndimage as ndi
    h2, w2 = small.shape[:2]
    rows = np.clip((np.arange(r0, r1) + 0.5) / (H / h2) - 0.5, 0, h2 - 1)
    cols = np.clip((np.arange(W) + 0.5) / (W / w2) - 0.5, 0, w2 - 1)
    rr, cc = np.meshgrid(rows, cols, indexing="ij")
    return np.stack([ndi.map_coordinates(small[..., c], [rr, cc], order=1) for c in range(3)], -1)


# ---------------------------------------------------------------- masks and arrays

def save_mask(path, mask):
    np.savez_compressed(path, bits=np.packbits(mask.astype(bool).ravel()), shape=np.array(mask.shape))


def load_mask(path):
    z = np.load(path)
    shape = tuple(int(v) for v in z["shape"])
    return np.unpackbits(z["bits"])[:shape[0] * shape[1]].reshape(shape).astype(bool)


def hwhm_threshold(values, bins, k_sigma=5.0):
    """Threshold above the main (noise) peak of a non-negative quantity.

    Peak = mode of the histogram; spread = half width at half maximum on the right of the peak,
    converted to a Gaussian sigma (HWHM = 1.1774 sigma). Threshold = peak + k_sigma * sigma.
    Returns (threshold, peak, sigma)."""
    h, e = np.histogram(values, bins=bins)
    centres = (e[:-1] + e[1:]) / 2
    i = int(np.argmax(h))
    half = h[i] / 2
    j = i
    while j + 1 < len(h) and h[j] > half:
        j += 1
    hwhm = max(centres[j] - centres[i], (e[1] - e[0]) / 2)
    sigma = hwhm / 1.1774
    return float(centres[i] + k_sigma * sigma), float(centres[i]), float(sigma)


def smooth1d(h, sigma_bins):
    from scipy.ndimage import gaussian_filter1d
    return gaussian_filter1d(np.asarray(h, float), sigma_bins)


# ---------------------------------------------------------------- record keeping

class Step:
    """Collects a step's parameters (with tags), results and timing; writes step.json and log.md."""

    def __init__(self, ctx: Ctx, name: str):
        self.ctx, self.label, self.name = ctx, ctx.label, name
        self.dir = step_dir(ctx, name, create=True)
        self.params, self.results = {}, {}
        self.t0 = time.time()
        self.log(f"start {name}")

    def param(self, key, value, tag, note=""):
        assert tag in "MLRSC", tag
        self.params[key] = dict(value=_plain(value), tag=tag, note=note)
        return value

    def result(self, key, value):
        self.results[key] = _plain(value)
        return value

    def log(self, msg):
        line = f"- {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')} [{self.name}] {msg}"
        Path(self.ctx.root).mkdir(parents=True, exist_ok=True)
        with open(Path(self.ctx.root) / "log.md", "a") as f:
            f.write(line + "\n")

    def finish(self):
        out = dict(step=self.name, label=self.label, seconds=round(time.time() - self.t0, 1),
                   params=self.params, results=self.results)
        write_json(self.dir / "step.json", out)
        self.log(f"done in {out['seconds']} s")


def _plain(v):
    if isinstance(v, dict):
        return {str(k): _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    if isinstance(v, np.ndarray):
        return _plain(v.tolist())
    if isinstance(v, (np.integer,)):
        return int(v)
    # Significant digits, not decimals: rounding to 4 decimals turned a pixel size of 0.00144
    # degrees into 0.0014, which put pixel positions up to 180 px off across a sheet.
    if isinstance(v, (np.floating, float)):
        return float(f"{float(v):.10g}")
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, Path):
        return str(v)
    return v


def write_json(path, obj):
    with open(path, "w") as f:
        json.dump(_plain(obj), f, indent=1)


def read_json(path):
    with open(path) as f:
        return json.load(f)


def need(path, what):
    if not Path(path).exists():
        raise FileNotFoundError(f"missing {path}: run {what} first")
    return path


def downscale(img, max_w):
    """PIL image, downscaled to at most max_w wide (keeps aspect)."""
    from PIL import Image
    if img.width <= max_w:
        return img, 1.0
    s = max_w / img.width
    return img.resize((max_w, max(1, round(img.height * s))), Image.LANCZOS), s
