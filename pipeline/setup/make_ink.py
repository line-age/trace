"""The first-generation ink mask: $TRACE_WORK/ink.tif (1 = ink).

prep.py, border_fit.py, borders.py, extend_text.py and learn_styles.py read this mask. Both
cuts are measured from the sheet's own pixels (common.sheet_valid):

  dark      mean RGB below the midpoint of the dark-ink mode and the paper mode of the grey
            histogram (the paper mode is the histogram's peak; the dark-ink mode is the peak
            below half of it)
  coloured  CIELAB chroma more than CHROMA_GAP above the paper's (the median chroma of pixels
            within a few grey levels of the paper mode), so pale coloured lines count as ink
            (the 1953 FPC sheet prints pipelines in black, pink and orange; pink and orange are
            lighter than any grey cut that leaves the paper out)

CHROMA_GAP is the same relative gap explain.ink_mask uses. On the 1937 sheet the cuts come out
at grey 119 (the old fixed cut was 110) and chroma 8.9 + 25, which adds about 2k pixels.
"""

import sys
from pathlib import Path

import numpy as np
from osgeo import gdal
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import S, SHEET, sheet_valid  # noqa: E402
from explain import rgb_to_lab  # noqa: E402

CHROMA_GAP = 25.0
ROWS = 512  # rows per block for the Lab conversion (memory only)


def thresholds(grey, chroma, valid):
    """(grey cut, chroma cut) measured from the valid pixels."""
    h = np.bincount(grey[valid].astype(int), minlength=256).astype(float)
    hs = ndi.gaussian_filter1d(h, 2)
    paper = int(np.argmax(hs))
    dark = int(np.argmax(hs[:paper // 2 + 1]))
    paper_c = float(np.median(chroma[valid & (np.abs(grey - paper) <= 3)]))
    return (dark + paper) / 2, paper_c + CHROMA_GAP, dict(paper_grey=paper, dark_grey=dark, paper_chroma=round(paper_c, 1))


def main():
    ds = gdal.Open(SHEET)
    a = ds.ReadAsArray()
    valid = sheet_valid(a)
    grey = a[:3].astype(np.float32).mean(0)
    chroma = np.empty(grey.shape, np.float32)
    for y in range(0, grey.shape[0], ROWS):
        lab = rgb_to_lab(a[:3, y:y + ROWS].transpose(1, 2, 0))
        chroma[y:y + ROWS] = np.hypot(lab[..., 1], lab[..., 2])
    g_cut, c_cut, info = thresholds(grey, chroma, valid)
    ink = valid & ((grey < g_cut) | (chroma > c_cut))
    out = gdal.GetDriverByName("GTiff").Create(str(S / "ink.tif"), ink.shape[1], ink.shape[0], 1, gdal.GDT_Byte,
                                               ["COMPRESS=DEFLATE"])
    out.SetGeoTransform(ds.GetGeoTransform())
    out.SetProjection(ds.GetProjection())
    out.GetRasterBand(1).WriteArray(ink.astype(np.uint8))
    out = None
    print(f"{info}: grey < {g_cut:g} or chroma > {c_cut:.1f}; ink {ink[valid].mean():.1%} of the sheet -> {S / 'ink.tif'}")


if __name__ == "__main__":
    main()
