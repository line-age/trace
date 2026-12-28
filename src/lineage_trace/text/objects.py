"""From OCR readings to label objects (research: text5.py round-5 object logic; bodies unchanged except that the
upper limit on numbers (`maxnum`, from each sheet's index table) is gone: no number is dropped for being large).

Readings of all passes are clustered into objects only when they can be the same label, the text is voted over the
passes, every reading of an object is tried against the gazetteer, and the number / word rules decide what is kept:
only real names and numbers, no loose letters."""
import re

import numpy as np

from . import gazetteer as TL
from . import reading as OP


def _poly(q):
    from shapely.geometry import Polygon
    p = Polygon(q)
    return p if p.is_valid else p.buffer(0)


def isolated(d, dets, k=1.6):
    """no other detection within k x the box height of this one (a real one-digit number stands alone; a digit
    split off a longer number or a lettering fragment has neighbours)"""
    q = np.asarray(d['q'], np.float32)
    c = q.mean(0)
    h = max(min(np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[3] - q[0])), 8)
    for e in dets:
        if e is d:
            continue
        qe = np.asarray(e['q'], np.float32)
        # distance from c to the other box (approx: to its nearest corner / centre)
        dmin = min(np.linalg.norm(qe - c, axis=1).min(), np.linalg.norm(qe.mean(0) - c))
        if dmin < k * h:
            return False
    return True


def _n(t):
    return re.sub(r'[^0-9a-z]', '', t.lower())


def similar(a, b):
    a, b = _n(a), _n(b)
    if not a or not b:
        return False
    if a in b or b in a:
        return True
    return TL.lev(a, b) <= 0.4 * max(len(a), len(b))


def cluster(dets, iou_thr=0.3, cont=0.6, area_ratio=0.4):
    order = sorted(range(len(dets)), key=lambda i: -OP.score_upright(dets[i]))
    polys = [_poly(d['q']) for d in dets]
    bnd = np.array([p.bounds for p in polys]).reshape(-1, 4)
    cl = []
    rb = np.zeros((0, 4))
    for i in order:
        p = polys[i]
        if p.area <= 0:
            continue
        b = bnd[i]
        hit = np.where((rb[:, 0] <= b[2]) & (rb[:, 2] >= b[0]) & (rb[:, 1] <= b[3]) & (rb[:, 3] >= b[1]))[0] if len(rb) else []
        for ci in hit:
            rep, mem = cl[ci]
            r = polys[rep]
            inter = p.intersection(r).area
            if inter <= 0:
                continue
            iou = inter / (p.area + r.area - inter)
            ctn = inter / min(p.area, r.area)
            ta, tb = _n(dets[i]['t']), _n(dets[rep]['t'])
            if ta and tb and ((ta.isdigit() and tb.isalpha()) or (ta.isalpha() and tb.isdigit())) and iou < 0.5:
                continue       # a number and a word only overlapping in part are two labels ('34' next to 'LINE')
            if iou > iou_thr or (ctn > cont and (min(p.area, r.area) / max(p.area, r.area) > area_ratio
                                                 or similar(dets[i]['t'], dets[rep]['t']))):
                mem.append(i); break
        else:
            cl.append((i, [i]))
            rb = np.vstack([rb, b[None]])
    return cl


def vote_text(dets, mem):
    tally = {}
    for i in mem:
        t = _n(dets[i]['t'])
        if t:
            v = tally.setdefault(t, {})
            v[dets[i]['p']] = max(v.get(dets[i]['p'], 0), dets[i]['c'] - (0 if OP.upright(dets[i]) else 0.5))
    return tally


JOINED = {}


def _joined_map():
    if not JOINED:
        import csv
        for r in csv.DictReader(open(TL.LEX_CSV)):
            toks = [t for t in re.split(r'[^a-z]+', r['CITY'].lower()) if t]
            if len(toks) > 1:
                JOINED[''.join(toks)] = ' '.join(toks)
                if toks[0] == 'mount':
                    JOINED['mt' + ''.join(toks[1:])] = 'mt ' + ' '.join(toks[1:])
    return JOINED


_JBL = {}


def _joined_by_last():
    if not _JBL:
        for j, sp in _joined_map().items():
            _JBL.setdefault(sp.split()[-1], []).append(j)
    return _JBL


def match_word(tok, nb, max_err=0.34, near_km=16, near_err=0.45, word_err=0.25, min_len=4, relax=True):
    """best lexicon word for one token. Places / counties within near_km may differ more (near_err); generic map
    words (pipe, station...) must be close (word_err). Returns (word, err, kind, km) or None."""
    if len(tok) < min_len or tok.isdigit():
        return None
    best = []
    for w, (kind, km) in nb.items():
        if abs(len(w) - len(tok)) <= max(2, 0.4 * len(w)):
            e = TL.lev(tok, w) / max(len(w), len(tok))
        else:
            e = 9
        frag = False
        if len(tok) >= 5 and len(w) > len(tok) and len(tok) >= 0.55 * len(w):
            ef = TL.lev_infix(tok, w) / len(tok) + 0.02
            if ef < e:
                e, frag = ef, True
        # looser spelling only for a single-word place / county close by, on the large-scale sheets, whole words
        loose = relax and km <= near_km and kind in ('place', 'county') and not frag and w not in _joined_map() \
            and len(tok) >= 5
        lim = word_err if kind == 'word' else (near_err if loose else max_err)
        if e <= lim:
            best.append((e - (0.05 if km <= near_km and kind != 'word' else 0), e, w, kind, km))
    if not best:
        return None
    best.sort()
    if len(best) > 1 and best[1][2] != best[0][2] and abs(best[1][0] - best[0][0]) < 1e-9:
        return None                    # two words equally good: do not guess
    _, e, w, kind, km = best[0]
    return w, round(e, 3), kind, round(km, 1)


def lex_object(cid, dets, mem, rep_xy, radius, known, **kw):
    """try every non-numeric reading of the object (whole, and per token); keep the best lexicon hit.
    Returns (text, info) or None."""
    nb = TL.nearby(*TL.pix2lonlat(cid, *rep_xy), radius)
    jm = _joined_map()
    nbj = dict(nb)
    by_last = _joined_by_last()
    for last in nb:                        # joined multi-word names whose words are nearby places
        for j in by_last.get(last, ()):
            if all(x in nb or x == 'mt' for x in jm[j].split()):
                nbj[j] = nb[last]
    cands = []
    for i in mem:
        raw = dets[i]['t'].lower()
        toks = [t for t in re.split(r'[^0-9a-z]+', raw) if t]
        if not toks or all(t.isdigit() for t in toks):
            continue
        whole = ''.join(toks)
        tries = [(whole, 'whole')] + ([(t, 'tok') for t in toks] if len(toks) > 1 else [])
        for t, how in tries:
            if t in known and (len(t) >= 6 or (len(t) >= 3 and t in nbj)):
                cands.append((0.0, -dets[i]['c'], t, how, 'known', 0))
                continue
            m = match_word(t, nbj, **dict(dict(relax=TL.km_per_px(cid) < 0.3), **kw))
            if m:
                cands.append((m[1], -dets[i]['c'], m[0], how, m[2], m[3]))
    if not cands:
        return None
    cands.sort()
    e, negc, w, how, kind, km = cands[0]
    return jm.get(w, w), dict(err=e, kind=kind, km=km)


def _geom(d):
    q = np.asarray(d['q'], np.float32)
    a, b = np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[3] - q[0])
    return q.mean(0), max(a, b), max(min(a, b), 6)


def merge_same_words(dets):
    """two objects that read as the same lexicon word close together are one label (a spaced name read in pieces,
    or one name found by two passes at slightly different places): keep the one with most votes / confidence.
    'Close' = within the other's length + 4 letter heights; for county / state names (letter-spaced, large) within
    3 letter heights per letter of the name."""
    order = sorted(range(len(dets)), key=lambda i: (-dets[i].get('votes', 1), -dets[i]['c']))
    kept = []
    for i in order:
        d = dets[i]
        t = d['t'].lower()
        if not d.get('lex') or _n(t).isdigit() or _n(t) in TL.MAP_WORDS:
            kept.append(d); continue
        c, L, h = _geom(d)
        dup = False
        for e in kept:
            if not e.get('lex') or e['t'].lower() != t:
                continue
            c2, L2, h2 = _geom(e)
            lim = max(L, L2) + 4 * max(h, h2)
            if d['lex'].get('kind') in ('county', 'state') or e['lex'].get('kind') in ('county', 'state'):
                lim = max(lim, 3 * max(h, h2) * len(_n(t)))
            if np.linalg.norm(c - c2) < lim:
                dup = True; break
        if not dup:
            kept.append(d)
    return kept


def recipe4_from_dets(dets, cid, one_digit_votes=3, one_digit_conf=1.01, lone_digit=True, lone_conf=0.8, word_votes=2,
                      lex_votes=1, lex=True, lexkw=None, strict_words=False, px_radius=80, word_conf=0.0,
                      leading_zero=False):
    """the round-5 object logic on any list of readings (each with 'p' = which pass / box source it came from).
    cid: a benchmark crop id, or for a whole map text4lex.MapRef(transform-based lon/lat function, km per pixel)"""
    dets = [d for d in dets if not (len(_n(d['t'])) == 1 and _n(d['t']).isalpha())]      # lone letters ('R.')
    k = TL.km_per_px(cid)
    radius = dict(place=max(TL.RADIUS_KM['place'], px_radius * k), county=max(TL.RADIUS_KM['county'], 3 * px_radius * k),
                  state=TL.RADIUS_KM['state'])
    known = TL.all_words()
    out = []
    for rep, mem in cluster(dets):
        tally = vote_text(dets, mem)
        if not tally:
            continue
        sc = {t: sum(v.values()) for t, v in tally.items()}
        tr = _n(dets[rep]['t'])
        tb = max(sc, key=sc.get)
        t = tb if sc[tb] > sc.get(tr, 0) + 0.5 else tr
        src = max((i for i in mem if _n(dets[i]['t']) == t), key=lambda i: dets[i]['c'])
        d = dict(dets[src], votes=len(tally.get(t, {})), npass=len({dets[i]['p'] for i in mem}))
        if not t.isdigit() and lex:
            q = np.asarray(d['q'], np.float32)
            hit = lex_object(cid, dets, mem, q.mean(0), radius, known, **(lexkw or {}))
            if hit:
                d.update(t=hit[0], lex=hit[1], t_ocr=dets[src]['t'])
        out.append(d)
    out = merge_same_words(out)
    keep = []
    for d in out:
        t = _n(d['t'])
        if t.isdigit():
            if not leading_zero and t.startswith('0'):      # no 0, no leading zero (index numbers start at 1)
                continue
            if len(t) == 1 and d['votes'] < one_digit_votes and d['c'] < one_digit_conf and \
                    not (lone_digit and t != '0' and d['c'] >= lone_conf and isolated(d, out)):
                continue
        else:
            if d.get('lex'):
                if d['votes'] < lex_votes:
                    continue
            elif strict_words or d['votes'] < word_votes or (d['votes'] < 2 and d['c'] < word_conf) \
                    or sum(ch.isalpha() for ch in t) < 3:
                continue          # a word outside the gazetteer needs 3+ letters
        keep.append(d)
    return keep
