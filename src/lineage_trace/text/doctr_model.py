"""docTR (Mindee): DBNet-ResNet50 detector + PARSeq recogniser, rotated-text mode (research: pipeline_2_text/models.py,
class DocTR, and fastmap.doctr_median; unchanged). Used as one extra pass of the quality mode on small sheets."""
from __future__ import annotations

import os

import cv2
import numpy as np


class DocTR:
    def __init__(self, weights_dir, device="cpu"):
        os.environ.setdefault("DOCTR_CACHE_DIR", str(weights_dir))     # weights are local, nothing is downloaded
        from doctr.models import ocr_predictor
        self.predictor = ocr_predictor(det_arch="db_resnet50", reco_arch="parseq", pretrained=True,
                                       assume_straight_pages=False, export_as_straight_boxes=False,
                                       detect_orientation=False, straighten_pages=False)
        self.predictor = self.predictor.to(device) if hasattr(self.predictor, "to") else self.predictor

    def __call__(self, rgb):
        h, w = rgb.shape[:2]
        page = self.predictor([rgb]).pages[0]
        out = []
        for block in page.blocks:
            for line in block.lines:
                for word in line.words:
                    g = np.asarray(word.geometry, np.float32)
                    if g.shape == (2, 2):                       # straight box -> quad
                        (x0, y0), (x1, y1) = g
                        g = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)
                    out.append((g * np.array([w, h], np.float32), word.value, float(word.confidence)))
        return out


_doctr = None


def doctr_median(img, weights_dir):
    """docTR on the 3x3-median-filtered tile; readings tagged p=900"""
    global _doctr
    if _doctr is None:
        _doctr = DocTR(weights_dir, "cpu")
    out = []
    for q, t, c in _doctr(cv2.medianBlur(img, 3)):
        if t.strip():
            out.append(dict(q=np.asarray(q, np.float32).round(1).tolist(), t=t, c=round(float(c), 4), m='doctr', rot=0,
                            s=1.0, p=900))
    return out
