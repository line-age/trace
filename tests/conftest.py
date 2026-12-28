"""A small synthetic sheet (georeferenced around Louisville, Kentucky) and a stand-in for the OCR models, so the
whole graph can be tested in seconds without weights. Tests marked `models` run the real text models and need
TRACE_WEIGHTS_DIR."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

W, H = 900, 700
ORIGIN = (-86.2, 38.6, 0.001)          # west, north, degrees per pixel


def draw_sheet() -> np.ndarray:
    img = np.full((H, W, 3), (236, 228, 205), np.uint8)                 # yellowed paper
    cv2.line(img, (60, 120), (840, 160), (25, 25, 25), 5, cv2.LINE_AA)          # black line, left to right
    cv2.line(img, (200, 40), (260, 660), (25, 25, 25), 5, cv2.LINE_AA)          # black line crossing it
    cv2.line(img, (80, 560), (820, 420), (200, 40, 40), 5, cv2.LINE_AA)         # red line
    cv2.line(img, (600, 60), (700, 640), (25, 25, 25), 5, cv2.LINE_AA)          # black line crossing both
    cv2.putText(img, "LOUISVILLE", (380, 345), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (25, 25, 25), 2, cv2.LINE_AA)
    cv2.putText(img, "34", (470, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (25, 25, 25), 2, cv2.LINE_AA)
    return img


def fake_run_specs(img_rgb, specs, **kw):
    """what the OCR passes would return for the synthetic sheet: the two labels, each read by two passes"""
    out = []
    for p in (0, 10):
        out.append(dict(q=[[378, 320], [532, 320], [532, 350], [378, 350]], t="LOUISVILE", c=0.93, p=p, rot=0, m="ppocrv5", src="dl", rec="v5"))
        out.append(dict(q=[[468, 98], [500, 98], [500, 124], [468, 124]], t="34", c=0.97, p=p, rot=0, m="ppocrv5", src="dl", rec="v5"))
    out.append(dict(q=[[100, 600], [112, 600], [112, 615], [100, 615]], t="R", c=0.9, p=0, rot=0, m="ppocrv5", src="dl", rec="v5"))
    return out


@pytest.fixture()
def sheet(tmp_path) -> Path:
    path = tmp_path / "sheet.tif"
    img = draw_sheet()
    with rasterio.open(path, "w", driver="GTiff", height=H, width=W, count=3, dtype="uint8", crs="EPSG:4326",
                       transform=from_origin(*ORIGIN[:2], ORIGIN[2], ORIGIN[2])) as dst:
        dst.write(np.transpose(img, (2, 0, 1)))
    return path


@pytest.fixture()
def framed(tmp_path) -> Path:
    """the synthetic sheet with a neat line 20 px inside its edge"""
    path = tmp_path / "framed.tif"
    img = draw_sheet()
    cv2.rectangle(img, (20, 20), (W - 21, H - 21), (25, 25, 25), 3)
    with rasterio.open(path, "w", driver="GTiff", height=H, width=W, count=3, dtype="uint8", crs="EPSG:4326",
                       transform=from_origin(*ORIGIN[:2], ORIGIN[2], ORIGIN[2])) as dst:
        dst.write(np.transpose(img, (2, 0, 1)))
    return path


@pytest.fixture()
def settings(tmp_path):
    from lineage_trace import Settings
    prompt = tmp_path / "prompt.md"
    prompt.write_text("Find the pipelines.")
    return Settings.load(None, **{"work_dir": str(tmp_path / "work"), "weights_dir": os.environ.get("TRACE_WEIGHTS_DIR", str(tmp_path / "weights")),
                                  "text.mode": "fast", "agent.prompt_file": str(prompt)})


@pytest.fixture()
def no_models(monkeypatch):
    from lineage_trace.text import ocr
    monkeypatch.setattr(ocr, "run_specs", fake_run_specs)
