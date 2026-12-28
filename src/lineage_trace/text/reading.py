"""Reading direction of a detection and the upright prior (research: ocrpost.py, bodies unchanged)."""
import math

import numpy as np


def reading_angle(d):
    """direction in which the recogniser read the box, degrees ccw from +x in the ORIGINAL image (y down).
    Valid for PP-OCR passes (no angle classifier): wide crops are read along pt0->pt1, tall crops top-to-bottom
    (checked: a page turned by 270 deg is read fine, one turned by 90 deg comes out upside down)."""
    q = np.asarray(d['q'], np.float32)
    w, h = np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[3] - q[0])
    v = (q[1] - q[0]) if h < 1.5 * w else (q[3] - q[0])
    return math.degrees(math.atan2(-v[1], v[0]))


def upright(d, limit=100):
    return abs(reading_angle(d)) <= limit


def score_upright(d, penalty=0.5):
    """merge score: recognition confidence, minus a penalty for upside-down readings (maps are lettered to be read
    from the bottom or the right, never upside down)"""
    return d['c'] - (0 if upright(d) else penalty)
