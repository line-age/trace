"""Georeferenced image input, scan collar and tiling (research: common/core.py; `nodata_collar` and the tiling are
unchanged)."""
from __future__ import annotations

import math
import threading
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import rasterio


class NotGeoreferenced(ValueError):
    """the input image has no coordinate reference system or no geotransform"""


@dataclass
class MapImage:
    path: Path
    id: str
    rgb: np.ndarray            # H x W x 3 uint8
    transform: rasterio.Affine
    crs: rasterio.crs.CRS
    valid: np.ndarray = field(repr=False, default=None)  # H x W bool (False on the black warp collar)

    @property
    def shape(self):
        return self.rgb.shape[:2]


def map_id(path: Path) -> str:
    return Path(path).stem.replace(" ", "_")


def read_map(path: str | Path) -> MapImage:
    """read a georeferenced RGB image (GeoTIFF or anything GDAL opens). Raises NotGeoreferenced / ValueError."""
    path = Path(path)
    with rasterio.open(path) as src:
        if src.crs is None or src.transform.is_identity:
            raise NotGeoreferenced(f"{path.name}: no CRS / geotransform - the workflow needs a georeferenced image")
        if src.count < 3:
            raise ValueError(f"{path.name}: {src.count} band(s); an RGB image is needed")
        arr = src.read([1, 2, 3])
        if arr.dtype != np.uint8:
            raise ValueError(f"{path.name}: {arr.dtype} bands; 8-bit RGB is needed")
        rgb = np.ascontiguousarray(np.transpose(arr, (1, 2, 0)))
        m = MapImage(path=path, id=map_id(path), rgb=rgb, transform=src.transform, crs=src.crs)
    m.valid = nodata_collar(rgb) == 0
    return m


_cache: dict = {}
_cache_lock = threading.Lock()


def load_map(path: str | Path) -> MapImage:
    """`read_map`, keeping the last image in memory: the nodes of one run all need the same sheet (0.2-0.4 GB decoded)"""
    key = str(Path(path).resolve())
    with _cache_lock:
        if key not in _cache:
            _cache.clear()
            _cache[key] = read_map(path)
        return _cache[key]


def lonlat_fn(m: MapImage):
    """function (x, y) in pixels -> (lon, lat) in degrees (EPSG:4326)"""
    tf = m.transform
    if m.crs.is_geographic:
        return lambda x, y: tf * (x, y)
    from pyproj import Transformer
    tr = Transformer.from_crs(m.crs, "EPSG:4326", always_xy=True)
    return lambda x, y: tr.transform(*(tf * (x, y)))


def km_per_pixel(m: MapImage) -> float:
    tf = m.transform
    h, w = m.shape
    if m.crs.is_geographic:       # the research formula, kept as it was for the EPSG:4326 sheets
        return 111.2 * abs(tf.a) * math.cos(math.radians(tf.f + tf.e * h / 2))
    f = lonlat_fn(m)
    (lo0, la0), (lo1, la1) = f(w / 2, h / 2), f(w / 2 + 100, h / 2)
    return 111.2 * math.hypot(la1 - la0, (lo1 - lo0) * math.cos(math.radians(la0))) / 100


def nodata_collar(rgb: np.ndarray) -> np.ndarray:
    """Georeferenced/warped scans have a pure-black collar. Only black regions that touch the image border
    count as nodata – black ink inside the map must stay valid."""
    import cv2
    dark = (rgb.max(axis=2) <= 12).astype(np.uint8)
    n, lab = cv2.connectedComponents(dark, connectivity=4)
    border = np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]])
    border = border[border > 0]
    return np.isin(lab, border).astype(np.uint8)


@dataclass
class Tile:
    idx: int
    y0: int
    x0: int
    y1: int
    x1: int
    # "core" = part of the tile that this tile owns (cores partition the image exactly)
    cy0: int
    cx0: int
    cy1: int
    cx1: int

    def in_core(self, x: float, y: float) -> bool:
        """x, y in *global* pixel coordinates"""
        return self.cx0 <= x < self.cx1 and self.cy0 <= y < self.cy1


def _starts(n: int, tile: int, step: int) -> list[int]:
    if n <= tile:
        return [0]
    s = list(range(0, n - tile, step)) + [n - tile]
    return sorted(set(s))


def _bounds(starts: list[int], tile: int, n: int) -> list[tuple[int, int]]:
    out = []
    for i, s in enumerate(starts):
        lo = 0 if i == 0 else (s + starts[i - 1] + tile) // 2
        hi = n if i == len(starts) - 1 else (starts[i + 1] + s + tile) // 2
        out.append((lo, hi))
    return out


def make_tiles(h: int, w: int, tile: int, overlap: int, valid: np.ndarray | None = None,
               min_valid: float = 0.01) -> list[Tile]:
    step = tile - overlap
    ys, xs = _starts(h, tile, step), _starts(w, tile, step)
    yb, xb = _bounds(ys, tile, h), _bounds(xs, tile, w)
    tiles = []
    for (y, (cy0, cy1)) in zip(ys, yb):
        for (x, (cx0, cx1)) in zip(xs, xb):
            y1, x1 = min(y + tile, h), min(x + tile, w)
            if valid is not None and valid[cy0:cy1, cx0:cx1].mean() < min_valid:
                continue
            tiles.append(Tile(len(tiles), y, x, y1, x1, cy0, cx0, cy1, cx1))
    return tiles
