"""PP-OCR passes through RapidOCR / onnxruntime (research: experiments/preprocessing/fastocr.py, bodies unchanged
except: run_specs takes ready-made page variants (`srcs`), and the weights folder comes from `set_weights_dir`).

A pass spec is (source, angle, mode, side[, detector, recogniser]):
  source  'dl' lines removed | 'bk' black ink + lines removed | 'red' / 'green' colour layer | 'sq' dl squeezed to half width
  angle   the page is turned by this many degrees before detection
  mode    'all' read every box | 'num' read only short boxes and keep only numbers (turned pages)
  side    the tile is scaled so that its short side has this many pixels for detection
Models: 'v5' PP-OCRv5 mobile (weights/ppocrv5) | 'v6' PP-OCRv6 small (ships inside rapidocr) |
        'v6m' PP-OCRv6 medium, 'v5s' PP-OCRv5 server (weights/ppocr_big)."""
import math
import os
import re
from pathlib import Path

import cv2
import numpy as np
from rapidocr.main import get_rotate_crop_image

from .pages import sources, turned

_eng = {}
THREADS = int(os.environ.get('TRACE_OCR_THREADS', '-1'))
MODEL = 'v5'
_WEIGHTS = None


def set_weights_dir(path):
    """folder that holds ppocrv5/ and ppocr_big/ (and doctr/)"""
    global _WEIGHTS
    _WEIGHTS = Path(path)


def _model_files(model):
    if model == 'v6':          # PP-OCRv6 small, shipped inside the rapidocr package
        import rapidocr
        d = Path(rapidocr.__file__).parent / 'models'
        return dict(det=d / 'PP-OCRv6_det_small.onnx', rec=d / 'PP-OCRv6_rec_small.onnx', keys=None, ver='PPOCRV6', typ='SMALL')
    if _WEIGHTS is None:
        raise RuntimeError('OCR weights folder not set (settings.weights_dir)')
    if model == 'v5':
        d = _WEIGHTS / 'ppocrv5'
        f = dict(det=d / 'det.onnx', rec=d / 'rec.onnx', keys=d / 'ppocrv5_dict.txt', ver='PPOCRV5', typ='MOBILE')
    elif model == 'v6m':       # PP-OCRv6 medium
        d = _WEIGHTS / 'ppocr_big'
        f = dict(det=d / 'PP-OCRv6_det_medium.onnx', rec=d / 'PP-OCRv6_rec_medium.onnx', keys=None, ver='PPOCRV6', typ='MEDIUM')
    elif model == 'v5s':       # PP-OCRv5 server
        d = _WEIGHTS / 'ppocr_big'
        f = dict(det=d / 'ch_PP-OCRv5_det_server.onnx', rec=d / 'ch_PP-OCRv5_rec_server.onnx', keys=d / 'ppocrv5_dict.txt',
                 ver='PPOCRV5', typ='SERVER')
    else:
        raise ValueError(f'unknown OCR model {model!r}')
    for k in ('det', 'rec'):
        if not f[k].exists():
            raise FileNotFoundError(f'OCR model file missing: {f[k]} (see scripts/download_models.sh)')
    return f


def engine(side=2048, thresh=0.2, box_thresh=0.3, unclip=1.6, batch=32, rec_w=64, model=None, det_model=None,
           rec_model=None):
    """rec_w: minimum width the recogniser pads every crop to (RapidOCR default 320 = 6.7 x height). Short crops
    (numbers) padded to 320 cost as much as a long word; 64 makes them ~3x cheaper.
    model / det_model / rec_model: 'v5' (PP-OCRv5 mobile) or 'v6' (PP-OCRv6 small, shipped with rapidocr)."""
    dm, rm = det_model or model or MODEL, rec_model or model or MODEL
    threads = THREADS
    key = (side, thresh, box_thresh, unclip, batch, rec_w, dm, rm)
    if key not in _eng:
        from rapidocr import ModelType, OCRVersion, RapidOCR
        D, R = _model_files(dm), _model_files(rm)
        params = {"Global.log_level": "warning", "Global.use_cls": False, "Global.text_score": 0.0,
                  "Det.model_path": str(D['det']), "Det.ocr_version": getattr(OCRVersion, D['ver']),
                  "Det.model_type": getattr(ModelType, D['typ']), "Det.limit_side_len": side, "Det.limit_type": 'min',
                  "Det.thresh": thresh, "Det.box_thresh": box_thresh, "Det.unclip_ratio": unclip,
                  "Rec.model_path": str(R['rec']), "Rec.ocr_version": getattr(OCRVersion, R['ver']),
                  "Rec.model_type": getattr(ModelType, R['typ']),
                  "Rec.rec_batch_num": batch, "Rec.rec_img_shape": [3, 48, rec_w]}
        if R['keys']:
            params["Rec.rec_keys_path"] = str(R['keys'])
        if threads > 0:
            params["EngineConfig.onnxruntime.intra_op_num_threads"] = threads
        _eng[key] = RapidOCR(params=params)
    return _eng[key]


def detect(img_rgb, **ekw):
    r = engine(**ekw)(np.ascontiguousarray(img_rgb[..., ::-1]), use_det=True, use_cls=False, use_rec=False)
    if r.boxes is None:
        return np.zeros((0, 4, 2), np.float32)
    return np.asarray(r.boxes, np.float32).reshape(-1, 4, 2)


def pad_quad(q, f=0.18):
    """enlarge a quad by f x its short side on every side"""
    q = np.asarray(q, np.float32)
    c = q.mean(0)
    u = q[1] - q[0]; v = q[3] - q[0]
    L, H = np.linalg.norm(u), np.linalg.norm(v)
    m = f * min(L, H)
    u = u / max(L, 1e-6); v = v / max(H, 1e-6)
    return np.array([q[0] - u * m - v * m, q[1] + u * m - v * m, q[2] + u * m + v * m, q[3] - u * m + v * m], np.float32)


def read_boxes(img_rgb, quads, short_ratio=2.2, rec_batch=64, pad=0.18, variants0=(0, 2), **ekw):
    """recognise each quad in up to 4 orientations. Returns list of dicts with q (reading-direction ordered), t, c,
    alts [(text, conf, k)]"""
    eng = engine(**ekw)
    bgr = np.ascontiguousarray(img_rgb[..., ::-1])
    items, imgs = [], []
    for bi, q in enumerate(quads):
        c = get_rotate_crop_image(bgr, pad_quad(q, pad) if pad else q.copy())
        h, w = c.shape[:2]
        if h < 4 or w < 4:
            continue
        # rapidocr turns crops with h / w >= 1.5 by 90 deg (reads them bottom-up); keep track of what was cut
        turned = h / max(w, 1) >= 1.5
        variants = list(variants0)
        hh, ww = (w, h) if turned else (h, w)
        if ww / max(hh, 1) < short_ratio:
            variants += [1, 3]
        for k in variants:
            v = np.rot90(c, k) if k else c
            items.append((bi, k, turned)); imgs.append(np.ascontiguousarray(v))
    from rapidocr.ch_ppocr_rec import TextRecInput
    txts, confs = [], []
    if imgs:
        r = eng._load_rec_model()(TextRecInput(img=imgs))
        txts += list(r.txts); confs += [float(s) for s in r.scores]
    per = {}
    for (bi, k, turned), t, c in zip(items, txts, confs):
        per.setdefault(bi, []).append((t.strip(), c, k, turned))
    out = []
    for bi, reads in per.items():
        q = np.asarray(quads[bi], np.float32)
        best = None
        for t, c, k, turned in reads:
            if not re.search(r'[0-9A-Za-z]', t):
                continue
            qq = reading_quad(q, k, turned)
            up = upright(qq)
            s = c - (0 if up else 0.5)
            if best is None or s > best[0]:
                best = (s, t, c, k, qq)
        if best is None:
            continue
        s, t, c, k, qq = best
        out.append(dict(q=qq.round(1).tolist(), t=t, c=round(c, 4), m='fast', rot=0, s=1.0, k=k,
                        alts=[(a, round(b, 3), kk) for a, b, kk, _ in reads if re.search(r'[0-9A-Za-z]', a)]))
    return out


def reading_quad(q, k, turned):
    """quad points re-ordered so that pt0 -> pt1 is the reading direction of variant k (k x 90 deg ccw turns of the
    straightened crop; 'turned' = rapidocr already turned the crop 90 deg)"""
    q = np.asarray(q, np.float32)
    # rapidocr crop: width along q0->q1 unless turned (then reading along q3->q0 ... bottom-up)
    w, h = np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[3] - q[0])
    if turned:
        base = np.array([q[3], q[0], q[1], q[2]])       # crop was turned ccw 90: reads from q3 to q0
    else:
        base = q
    # np.rot90(img, k) turns the crop ccw by k*90: reading direction of the turned crop corresponds to rolling
    # the corner order
    return np.roll(base, -k, axis=0) if k else base


def upright(q, limit=100):
    v = q[1] - q[0]
    a = math.degrees(math.atan2(-v[1], v[0]))
    return abs(a) <= limit


def run_specs(img_rgb, specs, max_ratio_num=2.8, det_model=None, rec_models=None, srcs=None):
    """det_model: detector ('v5' / 'v6', default MODEL); rec_models: recognisers that each read every box (their
    readings vote as separate passes); default: the detector's model"""
    if srcs is None:            # page variants not prepared beforehand (preprocess_text node): make them here
        srcs = sources(img_rgb, {s[0] for s in specs})
    out = []
    dm = det_model or MODEL
    rms = rec_models or (dm,)
    for p, spec in enumerate(specs):
        src, ang, mode, side = spec[:4]
        sdm = spec[4] if len(spec) > 4 and spec[4] else dm            # optional per-pass detector
        srms = tuple(spec[5].split(',')) if len(spec) > 5 and spec[5] else (rms if not (len(spec) > 4 and spec[4]) or rec_models else (sdm,))
        if src == 'sq':                # page squeezed to half width: letter-spaced names close up
            im = cv2.resize(srcs['dl'], None, fx=0.5, fy=1.0, interpolation=cv2.INTER_AREA)
        else:
            im = srcs[src]
        rr, M = turned(im, ang)
        if src == 'sq':
            M = (np.vstack([M, [0, 0, 1]]) @ np.array([[0.5, 0, 0], [0, 1, 0], [0, 0, 1]], np.float32))[:2].astype(np.float32)
        q = detect(rr, side=side, model=sdm)
        r = rr
        if not len(q):
            continue
        if mode == 'num':
            L = np.linalg.norm(q[:, 1] - q[:, 0], axis=1); H = np.linalg.norm(q[:, 3] - q[:, 0], axis=1)
            q = q[np.maximum(L, H) / np.maximum(np.minimum(L, H), 1) <= max_ratio_num]
            if not len(q):
                continue
        Mi = cv2.invertAffineTransform(M)
        if not len(q):
            continue
        for ri, rm in enumerate(srms):
            dets = read_boxes(r, q, short_ratio=0, variants0=(0,), side=side, rec_model=rm)
            for d in dets:
                if mode == 'num' and not re.fullmatch(r'\d{1,3}', d['t'].strip()):
                    continue
                qq = np.asarray(d['q'], np.float32)
                d['q'] = (np.c_[qq, np.ones(4)] @ Mi.T).round(1).tolist()
                d.update(rot=ang, p=p * 10 + ri, m='ppocrv5', src=src, rec=rm)
                out.append(d)
    return out
