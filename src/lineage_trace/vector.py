"""Pixel -> map coordinates, line attributes, GeoPackage output, previews (research: common/geo.py; the copied
functions are unchanged)."""
from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import cv2
import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely
from shapely.affinity import affine_transform
from shapely.geometry import LineString

from .raster import MapImage


def pix2geo(geom, transform):
    """shapely geometry in pixel (col, row) coords -> map CRS"""
    t = transform
    return affine_transform(geom, [t.a, t.b, t.d, t.e, t.c, t.f])


def line_colors(m: MapImage, lines: list[LineString]) -> list[str]:
    """median RGB under each line (hex) – handy to separate red/green/black pipelines later"""
    out = []
    for ls in lines:
        xy = np.asarray(ls.segmentize(2).coords)
        c = np.clip(xy[:, 0].astype(int), 0, m.rgb.shape[1] - 1)
        r = np.clip(xy[:, 1].astype(int), 0, m.rgb.shape[0] - 1)
        med = np.median(m.rgb[r, c], axis=0).astype(int)
        out.append("#%02x%02x%02x" % tuple(med))
    return out


def on_border_flags(geo_lines, zone, frac: float = 0.7, m: MapImage | None = None, lines_px=None) -> np.ndarray:
    """True where >= frac of a line lies inside the buffered border zone.
    Fast path (used when m and lines_px are given): rasterise the zone once and sample line vertices."""
    if zone is None or len(geo_lines) == 0:
        return np.zeros(len(geo_lines), bool)
    if m is not None and lines_px is not None:
        from rasterio.features import rasterize
        mask = rasterize([zone], out_shape=m.shape, transform=m.transform, fill=0, default_value=1, dtype="uint8")
        out = np.zeros(len(lines_px), bool)
        for i, ls in enumerate(lines_px):
            xy = np.asarray(ls.segmentize(4).coords)
            c = np.clip(xy[:, 0].astype(int), 0, m.shape[1] - 1)
            r = np.clip(xy[:, 1].astype(int), 0, m.shape[0] - 1)
            out[i] = mask[r, c].mean() >= frac
        return out
    arr = np.asarray(geo_lines, dtype=object)
    inside = shapely.length(shapely.intersection(arr, zone))
    return inside >= frac * shapely.length(arr)


def preview_base(m: MapImage, max_w: int = 3000):
    h, w = m.shape
    s = min(1.0, max_w / w)
    img = cv2.resize(m.rgb, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    # fade the map so overlays stand out
    img = (img.astype(np.float32) * 0.55 + 255 * 0.45).astype(np.uint8)
    return img, s


def save_preview(path: Path, img_rgb: np.ndarray):
    cv2.imwrite(str(path), cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))


def draw_lines(img, lines_px, s, color=(220, 0, 0), thickness=1):
    for ls in lines_px:
        pts = (np.asarray(ls.coords) * s).astype(np.int32)
        cv2.polylines(img, [pts], False, color, thickness, cv2.LINE_AA)
    return img


def draw_polys(img, polys_px, s, color=(0, 90, 220), thickness=1):
    for p in polys_px:
        pts = (np.asarray(p.exterior.coords) * s).astype(np.int32)
        cv2.polylines(img, [pts], True, color, thickness, cv2.LINE_AA)
    return img

# ----------------------------------------------------------------------------- state borders
_BORDER_CACHE: dict = {}


def border_zone(shp, buffer_deg: float, m: MapImage):
    """Buffered modern state boundaries clipped to the map extent (in map CRS), or None when no file is given.
    Research: common/geo.border_zone; for a map that is not in degrees the zone is built in EPSG:4326 and reprojected."""
    if not shp or not Path(shp).exists():
        return None
    key = (str(shp), m.id, buffer_deg)
    if key in _BORDER_CACHE:
        return _BORDER_CACHE[key]
    h, w = m.shape
    west, south, east, north = rasterio.transform.array_bounds(h, w, m.transform)
    bbox = shapely.box(min(west, east), min(south, north), max(west, east), max(south, north))
    states = gpd.read_file(shp)
    if m.crs.is_geographic:
        states = states.to_crs(m.crs)
        bnd = shapely.union_all(states.boundary.simplify(buffer_deg / 4).values).intersection(bbox)
        zone = bnd.buffer(buffer_deg, quad_segs=2)
    else:
        states = states.to_crs("EPSG:4326")
        z = shapely.union_all(states.boundary.simplify(buffer_deg / 4).values).buffer(buffer_deg, quad_segs=2)
        zone = gpd.GeoSeries([z], crs="EPSG:4326").to_crs(m.crs).iloc[0].intersection(bbox)
    shapely.prepare(zone)
    _BORDER_CACHE[key] = zone
    return zone


# ----------------------------------------------------------------------------- lengths
def length_km(geom, crs) -> float:
    """geodesic length of a line geometry given in `crs`"""
    from pyproj import Geod
    if geom is None or geom.is_empty:
        return 0.0
    if not rasterio.crs.CRS.from_user_input(crs).is_geographic:
        geom = gpd.GeoSeries([geom], crs=crs).to_crs("EPSG:4326").iloc[0]
    return float(Geod(ellps="WGS84").geometry_length(geom)) / 1000.0


# ----------------------------------------------------------------------------- GeoPackage
def frame(records: list[dict], geoms, crs, columns: dict[str, str] | None = None) -> gpd.GeoDataFrame:
    """GeoDataFrame with a fixed column order / dtypes (`columns`: name -> pandas dtype), also when there are no rows"""
    df = pd.DataFrame(records)
    if columns:
        for c, dt in columns.items():
            if c not in df.columns:
                df[c] = pd.Series(dtype=dt)
        df = df[list(columns)].astype(columns)
    return gpd.GeoDataFrame(df, geometry=list(geoms), crs=crs)


def write_gpkg(path: Path, layers: dict[str, gpd.GeoDataFrame], geometry_types: dict[str, str] | None = None) -> Path:
    """write all layers into one GeoPackage. The file is built in a temporary folder and copied into place in one
    go, so a reader never sees a half-written file (and SQLite needs no journal next to the target)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    geometry_types = geometry_types or {}
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td) / path.name
        for name, gdf in layers.items():
            kw = dict(geometry_type=geometry_types[name]) if name in geometry_types else {}
            gdf.to_file(tmp, layer=name, driver="GPKG", engine="pyogrio", **kw)
        shutil.copyfile(tmp, path)
    return path
