"""Step 01: inspect the inputs (prompt kit v2h5, `tools/prep/inspect_inputs.py`).

- The map: size, bands, CRS, geotransform, pixel size, extent.
- Warp fill: the constant pure-black (0,0,0) area a warp leaves around the scan, connected to
  the raster edge, grown by the resampling ring. Every later step ignores it.

The support files (state and county lines: reprojected, clipped, filtered by date) come with the optional inputs
of a later phase; until then `support` is empty. The map part is read with rasterio instead of GDAL; the values
are the same, the names of band types and colours are GDAL's.

Writes 01_inputs/: inputs.json, fill.npz, step.json.
"""
from __future__ import annotations

import numpy as np
import rasterio
from scipy import ndimage as ndi

from . import common as C

_GDAL_TYPE = dict(uint8="Byte", int8="Int8", uint16="UInt16", int16="Int16", uint32="UInt32", int32="Int32",
                  float32="Float32", float64="Float64")


def map_info(path):
    from pyproj import CRS
    with rasterio.open(path) as ds:
        gt = ds.transform.to_gdal()
        W, H = ds.width, ds.height
        crs = CRS.from_wkt(ds.crs.to_wkt()) if ds.crs else None
        epsg = crs.to_epsg() if crs is not None else None
        bands = [dict(band=i + 1, type=_GDAL_TYPE.get(dt, dt), colour=ci.name.capitalize(), nodata=nd)
                 for i, (dt, ci, nd) in enumerate(zip(ds.dtypes, ds.colorinterp, ds.nodatavals))]
    x0, y0 = gt[0], gt[3]
    x1, y1 = gt[0] + W * gt[1] + H * gt[2], gt[3] + W * gt[4] + H * gt[5]
    return dict(path=str(path), width=W, height=H, bands=bands, crs_name=crs.name if crs is not None else None,
                epsg=str(epsg) if epsg is not None else None, geotransform=list(gt),
                pixel_size=[gt[1], gt[5]], rotated=bool(gt[2] or gt[4]),
                extent=dict(xmin=min(x0, x1), xmax=max(x0, x1), ymin=min(y0, y1), ymax=max(y0, y1)))


def warp_fill(rgb, ring):
    """Pure (0,0,0) pixels connected to the raster edge, grown by `ring` px."""
    black = (rgb[..., 0] == 0) & (rgb[..., 1] == 0) & (rgb[..., 2] == 0)
    lab, n = ndi.label(black)
    edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    edge = edge[edge > 0]
    fill = np.isin(lab, edge)
    if ring > 0 and fill.any():
        fill = ndi.binary_dilation(fill, iterations=ring)
    return fill


def run(ctx: C.Ctx):
    step = C.Step(ctx, "01_inputs")
    info = map_info(ctx.map)
    step.log(f"map {info['width']} x {info['height']}, {len(info['bands'])} bands, {info['crs_name']}")

    rgb = C.read_rgb(ctx.map)
    ring = step.param("fill_ring_px", 2, "C",
                      "pixels next to the warp fill are blended with it by resampling (cubic kernel half-width 2)")
    fill = warp_fill(rgb, ring)
    C.save_mask(step.dir / "fill.npz", fill)
    info["warp_fill_fraction"] = float(fill.mean())
    step.log(f"warp fill {fill.mean():.1%} of the raster")

    sup = {}
    C.write_json(step.dir / "inputs.json", dict(label=ctx.label, map=info, date=ctx.date, support=sup))
    step.result("warp_fill_fraction", info["warp_fill_fraction"])
    step.result("support_written", {k: v["written"] for k, v in sup.items()})
    step.finish()
