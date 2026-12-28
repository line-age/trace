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

# ----------------------------------------------------------------------------- reference lines (states, counties)
_DATE_KEYS = ("START", "END")


def _ogr_name(geometry_type: str | None) -> str | None:
    """GDAL's spelling of a geometry type ("MultiPolygon" -> "Multi Polygon"), as the kit's inputs.json has it"""
    import re
    return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", geometry_type) if geometry_type else geometry_type


def _yyyymmdd(v) -> int | None:
    if v is None or (isinstance(v, float) and np.isnan(v)) or v is pd.NaT:
        return None
    s = str(v).replace("/", "").replace("-", "")[:8]
    return int(s) if s.isdigit() else None


def _date_fields(fields, dtypes) -> tuple[str, str] | None:
    """START*/END* field pair; integer (yyyymmdd) fields preferred over date or string ones (prompt kit, step 01)"""
    def pick(prefix):
        c = [(n, t) for n, t in zip(fields, dtypes) if str(n).upper().startswith(prefix)]
        c.sort(key=lambda nt: not str(nt[1]).startswith("int"))
        return c[0][0] if c else None
    s, e = pick("START"), pick("END")
    return (s, e) if s and e else None


def as_lines(g):
    """the line parts of a geometry as one MultiLineString, or None (points and empty parts are dropped)"""
    if g is None or g.is_empty:
        return None
    if g.geom_type in ("Polygon", "MultiPolygon"):
        g = g.boundary
    parts = [p for p in shapely.get_parts(g) if p.geom_type in ("LineString", "LinearRing", "MultiLineString")]
    lines = [q for p in parts for q in (p.geoms if p.geom_type == "MultiLineString" else [p])]
    lines = [LineString(q.coords) for q in lines if len(q.coords) >= 2]
    return shapely.MultiLineString(lines) if lines else None


def map_bbox(m: MapImage):
    h, w = m.shape
    west, south, east, north = rasterio.transform.array_bounds(h, w, m.transform)
    return shapely.box(min(west, east), min(south, north), max(west, east), max(south, north))


def read_reference(path, crs, bbox, date: int | None = None) -> tuple[gpd.GeoDataFrame, list[dict]]:
    """the lines of every layer of a vector file (state borders, county lines), in `crs`, clipped to `bbox` (a
    polygon in `crs`). Polygons become their boundary lines, lines are taken as they are, points are dropped. If
    `date` (yyyymmdd) is given and a layer has START*/END* date fields, only the records valid on that date are kept
(the run's map date, for a file of historical county lines); the record then says the date, how many were kept,
and warns when an id is still repeated or an id of the map extent has no record valid on that date.

    Returns the lines (columns layer, src_fid, name; MultiLineString) and one record per layer as the prompt kit's
    step 01 writes it in inputs.json (geometry type, features, fields, date range, repeated ids, warning)."""
    import pyogrio
    from pyproj import CRS
    crs = CRS.from_user_input(crs)
    frames, recs = [], []
    for lname, _ in pyogrio.list_layers(path):
        info = pyogrio.read_info(path, layer=lname)
        src = CRS.from_user_input(info["crs"]) if info.get("crs") else None
        fields = [str(f) for f in info["fields"]]
        rec = dict(name=str(lname), geometry=_ogr_name(info.get("geometry_type")), features=int(info["features"]),
                   crs=src.name if src is not None else None,
                   fields=[[f, str(t)] for f, t in zip(fields, info["dtypes"])])
        env = (gpd.GeoSeries([bbox], crs=crs).to_crs(src).total_bounds if src is not None and not src.equals(crs)
               else bbox.bounds)
        df = gpd.read_file(path, layer=lname, bbox=tuple(env), engine="pyogrio", fid_as_index=True)
        dfields = _date_fields(fields, info["dtypes"])
        name_field = next((f for f in fields if f.upper() in ("NAME", "NAME_EN", "NAMELSAD")), None)
        id_field = next((f for f in fields if f.upper() in ("ID", "FIPS", "GEOID")), name_field)
        rec["in_map_extent"] = len(df)
        ids = list(df[id_field]) if id_field else []          # before the date filter: repeats are dated versions
        if dfields:
            starts = [_yyyymmdd(v) for v in df[dfields[0]]]
            ends = [_yyyymmdd(v) for v in df[dfields[1]]]
            if date is not None:
                keep = [s is not None and t is not None and s <= date <= t for s, t in zip(starts, ends)]
                df = df[keep]
                rec["date"], rec["kept"] = int(date), len(df)
        if src is not None and not src.equals(crs):
            df = df.to_crs(crs)
        geoms = [as_lines(shapely.intersection(as_lines(g) or shapely.MultiLineString(), bbox)) if g is not None else None
                 for g in df.geometry]
        ok = [g is not None for g in geoms]
        out = gpd.GeoDataFrame(dict(layer=str(lname), src_fid=[int(i) for i in df.index[ok]],
                                    name=[str(v) for v in (df[name_field][ok] if name_field else [None] * sum(ok))]),
                               geometry=[g for g in geoms if g is not None], crs=crs)
        frames.append(out)
        rec["written"] = len(out)
        repeated = len(ids) - len(set(ids)) if (id_field and dfields) else None
        rec["id_field"], rec["repeated_ids"] = id_field, repeated
        if dfields:
            s_ok, e_ok = [s for s in starts if s is not None], [e for e in ends if e is not None]
            rec["date_fields"] = list(dfields)
            rec["date_range"] = [min(s_ok), max(e_ok)] if s_ok and e_ok else None
            rec["all_valid_window"] = [max(s_ok), min(e_ok)] if s_ok and e_ok else None    # every record valid at once
            if date is None and repeated:
                rec["warning"] = (f"{repeated} features repeat an id ({id_field}): several dated versions overlap the "
                                  "map and no map date is set; give the map date (--map-date)")
            elif date is not None and id_field:
                after = list(df[id_field])
                said = []
                if len(after) != len(set(after)):
                    said.append(f"{len(after) - len(set(after))} features valid on {date} repeat an id ({id_field}): "
                                "their dates overlap")
                gone = sorted(set(map(str, ids)) - set(map(str, after)))
                if gone:
                    said.append(f"{len(gone)} {id_field} values of the map extent have no record valid on {date} "
                                f"({', '.join(gone[:5])}{', ...' if len(gone) > 5 else ''})")
                if said:
                    rec["warning"] = "; ".join(said)
        recs.append(rec)
    lines = (pd.concat(frames, ignore_index=True) if frames
             else gpd.GeoDataFrame(dict(layer=[], src_fid=[], name=[]), geometry=[], crs=crs))
    return gpd.GeoDataFrame(lines, geometry="geometry", crs=crs), recs


def geo2pix(geom, transform):
    inv = ~transform
    return affine_transform(geom, [inv.a, inv.b, inv.d, inv.e, inv.c, inv.f])


def border_zone(lines, buffer_deg: float, m: MapImage):
    """the zone within `buffer_deg` of reference lines (geometries in the map CRS: lines, or polygons whose
    boundaries are taken), clipped to the map extent; None when there are no lines. Research: common/geo.border_zone,
    which took the `.boundary` of the file's features: right for polygons, but the boundary of a line is its two end
    points, so a lines file gave a zone of small circles. For a map that is not in degrees the zone is built in
    EPSG:4326 (the buffer is in degrees) and reprojected."""
    geoms = [g for g in (as_lines(g) for g in lines) if g is not None]
    if not geoms:
        return None
    bbox = map_bbox(m)
    if m.crs.is_geographic:
        bnd = shapely.union_all([shapely.simplify(g, buffer_deg / 4) for g in geoms]).intersection(bbox)
        zone = bnd.buffer(buffer_deg, quad_segs=2)
    else:
        g4326 = gpd.GeoSeries(geoms, crs=m.crs).to_crs("EPSG:4326")
        z = shapely.union_all(g4326.simplify(buffer_deg / 4).values).buffer(buffer_deg, quad_segs=2)
        zone = gpd.GeoSeries([z], crs="EPSG:4326").to_crs(m.crs).iloc[0].intersection(bbox)
    if zone.is_empty:
        return None
    shapely.prepare(zone)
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
