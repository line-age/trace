"""Through-lines: join the short centre-line pieces around junctions into lines that continue across them.

The skeleton of a busy area is a web of short pieces: every crossing splits every line, and a hub where several thick
lines meet is a blob with a meaningless mesh inside. Outside the junctions the pieces ("arms") are traced cleanly, so:
  1. cut out every junction (a small disc around each skeleton junction, plus the thick hub blobs);
  2. each arm end that touches a junction is a "port" with a position and a direction;
  3. inside each junction pair the ports that continue each other in a straight line;
  4. chain paired arms into one polyline per through-line; a port without partner is a branch that ends there.
"""
import math
import numpy as np, cv2
from skimage.morphology import skeletonize
from .inkmask import remove_small


def thick_blobs(mask, max_width=11):
    """parts of a line mask wider than a line: where lines are drawn on top of each other (hubs)"""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max_width, max_width))
    return remove_small(cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, k).astype(bool), max_width * max_width * 2)


def _ang(u, v):
    return math.degrees(math.acos(float(np.clip(np.dot(u, v), -1.0, 1.0))))


def remove_rungs(sk, max_len=8, min_side=45, max_run=25):
    """delete 'rungs': short skeleton bridges between two lines that run side by side (a screen dot or a blur bridge in
    the gap between them). A rung is a junction-to-junction branch up to max_len px that meets, at BOTH ends, two other
    branches which continue each other straight (within max_run degrees) while the rung stands off at min_side or more.
    The short bridge inside an X crossing is not a rung: there the other two branches form a V."""
    from skan import Skeleton, summarize
    sk = skeletonize(sk.astype(bool))
    if sk.sum() < 10:
        return sk
    S = Skeleton(sk)
    df = summarize(S, separator='-')
    inc = {}
    for i, (a, b) in enumerate(zip(df['node-id-src'].values, df['node-id-dst'].values)):
        inc.setdefault(int(a), []).append((i, 0)); inc.setdefault(int(b), []).append((i, 1))

    def outdir(i, e, n=7):
        rc = S.path_coordinates(i)
        if e == 1:
            rc = rc[::-1]
        d = rc[min(n, len(rc) - 1)] - rc[0]
        return d / (np.linalg.norm(d) + 1e-6)

    kill = []
    short = np.where((df['branch-type'].values == 2) & (df['branch-distance'].values <= max_len))[0]
    for i in short:
        ok = True
        for e, node in ((0, int(df['node-id-src'].values[i])), (1, int(df['node-id-dst'].values[i]))):
            others = [x for x in inc[node] if x[0] != i]
            if len(others) != 2:
                ok = False; break
            d0, d1, dr = outdir(*others[0]), outdir(*others[1]), outdir(i, e, 4)
            if _ang(d0, -d1) > max_run or min(_ang(dr, d0), _ang(dr, d1)) < min_side:
                ok = False; break
        if ok:
            kill.append(i)
    out = sk.copy()
    for i in kill:
        rc = S.path_coordinates(i).astype(int)[1:-1]
        out[rc[:, 0], rc[:, 1]] = False
    return skeletonize(out) if kill else sk


def drop_glyphs(sk, max_size=27, straight=0.8, width=None, min_width=1.5):
    """remove lettering the OCR boxes did not cover: connected pieces of centre-line no bigger than a letter
    (bounding box up to max_size px) that are not a plain straight stroke, i.e. they contain a loop or a junction, or
    they are curved (end-to-end distance below `straight` x their length). Straight short pieces stay: they are the
    dashes of dashed lines. With `width` (ink width per pixel), hairline pieces (median width below min_width) stay
    as well: lettering is never that thin, broken-up streams on the Kentucky sheets are."""
    sk = sk.astype(bool)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(sk.astype(np.uint8), connectivity=8)
    if n <= 1:
        return sk
    s8 = sk.astype(np.uint8)
    nb = cv2.filter2D(s8, -1, np.ones((3, 3), np.float32)) * s8
    small = np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]) <= max_size
    small[0] = False
    n_end = np.bincount(lab[nb == 2], minlength=n)
    n_jun = np.bincount(lab[nb >= 4], minlength=n)
    kill = small & ((n_jun > 0) | (n_end == 0))
    ys, xs = np.nonzero((nb == 2) & small[lab] & ~kill[lab])          # simple open paths: check straightness
    ends = {}
    for y, x in zip(ys, xs):
        ends.setdefault(int(lab[y, x]), []).append((x, y))
    for c, e in ends.items():
        if len(e) == 2:
            chord = float(np.hypot(e[0][0] - e[1][0], e[0][1] - e[1][1]))
            if chord < straight * stats[c, cv2.CC_STAT_AREA]:
                kill[c] = True
    if width is not None:
        for c in np.nonzero(kill)[0]:
            x, y, w, h = stats[c, :4]
            sel = lab[y:y + h, x:x + w] == c
            if np.median(width[y:y + h, x:x + w][sel]) < min_width:
                kill[c] = False
    return sk & ~kill[lab]


def _planar_matching(n, weight):
    """maximum-weight non-crossing matching of n points in cyclic order; weight(i, j) -> float or None (not allowed).
    Returns list of (i, j)."""
    w = [[None] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            w[i][j] = weight(i, j)
    M = [[0.0] * (n + 1) for _ in range(n + 1)]            # M[i][j]: best for points i .. j-1
    choice = [[-1] * (n + 1) for _ in range(n + 1)]
    for length in range(2, n + 1):
        for i in range(0, n - length + 1):
            j = i + length
            best, ch = M[i + 1][j], -1
            for k in range(i + 1, j):
                if w[i][k] is not None:
                    v = w[i][k] + M[i + 1][k] + M[k + 1][j]
                    if v > best + 1e-9:
                        best, ch = v, k
            M[i][j], choice[i][j] = best, ch
    out, stack = [], [(0, n)]
    while stack:
        i, j = stack.pop()
        if j - i < 2:
            continue
        k = choice[i][j]
        if k < 0:
            stack.append((i + 1, j))
        else:
            out.append((i, k)); stack.append((i + 1, k)); stack.append((k + 1, j))
    return out


def _offset(p, d):
    """polyline p (N x 2, xy) shifted sideways by d pixels (left of the direction of travel for d > 0)"""
    n = len(p)
    k = min(4, n - 1)
    t = np.empty_like(p)
    t[k:-k] = p[2 * k:] - p[:-2 * k] if n > 2 * k else p[-1] - p[0]
    t[:k] = p[k] - p[0] if n > k else p[-1] - p[0]
    t[-k:] = p[-1] - p[-1 - k] if n > k else p[-1] - p[0]
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-6)
    return p + d * np.c_[-t[:, 1], t[:, 0]]


def build_strokes(sk, hubs=None, r_junction=5, tail=18, max_angle=28, relaxed=None, min_len=15, support=None,
                  min_support=0.85, debug=None, width=None, w0=None, cls=None, bends=True, parallels=True,
                  bend_max=70, bend_y=60, bend_margin=15, lat_max=None, detour=1.15, along_min=0.6):
    """sk: bool skeleton raster; hubs: optional bool mask of thick blobs.
    Two arms are joined across a junction when they continue each other within max_angle degrees; for arms far apart
    (a big junction) the tolerance shrinks, and with `support` (the ink mask) the straight connection must run on ink.
    bends: lines that turn at a junction. After the straight joins, if exactly two ends are left in a junction they are
      joined (up to bend_max degrees); in a junction of three ends with no straight pair, the two that bend least are
      joined if that bend is under bend_y and clearly smaller (bend_margin) than the alternatives. Needs same ink class
      (`cls`: label raster, e.g. 1 black / 2 colour) and similar stroke width when those are given.
    parallels: with `width` (stroke width in px at every mask pixel) and `w0` (width of one line), an arm about twice as
      wide as a line is two lines drawn touching and is replaced by two parallel arms, which then pair up separately
      with the lines that leave the run at its ends.
    relaxed: optional second, looser angle for what is left (more wrong joins).
    Returns a list of dicts: xy (N x 2 float, pixel coords), n_arms, n_hubs (junctions passed), n_bends (joins made by
    the bend rules), parallel (True if part of it was split out of a double-width run), max_hub_px, max_join_px
    (longest straight connection drawn across a junction: the longer, the less certain the join), length."""
    from skan import Skeleton
    if lat_max is None:
        lat_max = 1e9          # no limit by default: tried 0.6 x line width + 1, fewer wrong joins but more missed ones
    sk = skeletonize(sk.astype(bool))
    s8 = sk.astype(np.uint8)
    nb = cv2.filter2D(s8, -1, np.ones((3, 3), np.float32)) * s8
    Z = cv2.dilate((nb >= 4).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_junction + 1,) * 2))
    if hubs is not None:
        Z |= cv2.dilate(hubs.astype(np.uint8), np.ones((5, 5), np.uint8))
    nh, zlab, zstat, _ = cv2.connectedComponentsWithStats(Z, connectivity=8)
    arms_img = remove_small(sk & (Z == 0), 2, connectivity=2)
    if arms_img.sum() < 2:
        return []
    S = Skeleton(arms_img)
    raw = [S.path_coordinates(i).astype(np.float32)[:, ::-1] for i in range(S.n_paths)]     # (x, y)
    raw = [p for p in raw if len(p) >= 2]
    H, W = sk.shape

    def hub_at(p):
        x, y = int(round(p[0])), int(round(p[1]))
        w = zlab[max(y - 1, 0):min(y + 2, H), max(x - 1, 0):min(x + 2, W)].ravel()
        w = w[w > 0]
        return int(np.bincount(w).argmax()) if len(w) else 0

    def sample(img, p, fn=np.median):
        return fn(img[np.clip(p[:, 1].astype(int), 0, H - 1), np.clip(p[:, 0].astype(int), 0, W - 1)])

    # arms: path, hub at each end, stroke width, ink class, id of the run it was split from (-1 = not split)
    paths, ends_hub, awidth, acls, parent = [], [], [], [], []
    for p in raw:
        loop = len(p) > 2 and np.allclose(p[0], p[-1])
        hh = (0, 0) if loop else (hub_at(p[0]), hub_at(p[-1]))
        wd = float(sample(width, p)) if width is not None else 0.0
        c = int(sample(cls, p, lambda v: np.bincount(v).argmax())) if cls is not None else 0
        k = 1
        if parallels and width is not None and w0 and not loop and c in (0, 1) and len(p) >= 3 * w0 and wd >= 1.7 * w0:
            k = int(np.clip(round(wd / w0), 2, 4))
        if k == 1:
            paths.append(p); ends_hub.append(hh); awidth.append(wd); acls.append(c); parent.append(-1)
        else:
            pid = len(paths)
            for i in range(k):
                paths.append(_offset(p, (i - (k - 1) / 2) * wd / k).astype(np.float32))
                ends_hub.append(hh); awidth.append(wd / k); acls.append(c); parent.append(pid)

    ports = {}                                   # hub id -> list of (arm, end, pos, inward unit dir or None)
    for a, p in enumerate(paths):
        for e in (0, 1):
            h = ends_hub[a][e]
            if not h:
                continue
            end = p[0] if e == 0 else p[-1]
            back = p[min(tail, len(p) - 1)] if e == 0 else p[max(len(p) - 1 - tail, 0)]
            d = end - back
            n = float(np.linalg.norm(d))
            ports.setdefault(h, []).append((a, e, end, d / n if (n > 0 and len(p) >= 6) else None))

    def alike(a, b):
        if cls is not None and acls[a] != acls[b]:
            return False
        if width is not None and min(awidth[a], awidth[b]) > 0 and max(awidth[a], awidth[b]) / min(awidth[a], awidth[b]) > 1.7:
            return False
        return True

    hub_lab = cv2.connectedComponents(hubs.astype(np.uint8), connectivity=8)[1] if hubs is not None else None
    partner, attach, bent, bundled, via = {}, {}, set(), set(), {}

    def on_ink(poly):
        """share of a polyline that lies on ink"""
        hit = n_all = 0
        for p0, p1 in zip(poly[:-1], poly[1:]):
            v = p1 - p0; n = max(int(np.linalg.norm(v)), 1)
            xs = np.clip(np.round(p0[0] + v[0] * np.arange(n + 1) / n).astype(int), 0, W - 1)
            ys = np.clip(np.round(p0[1] + v[1] * np.arange(n + 1) / n).astype(int), 0, H - 1)
            hit += int(support[ys, xs].sum()); n_all += n + 1
        return hit / max(n_all, 1)

    def route(p0, p1):
        """path from p0 to p1 through the ink"""
        from skimage.graph import route_through_array
        x0, y0 = int(max(min(p0[0], p1[0]) - 30, 0)), int(max(min(p0[1], p1[1]) - 30, 0))
        x1, y1 = int(min(max(p0[0], p1[0]) + 31, W)), int(min(max(p0[1], p1[1]) + 31, H))
        cost = np.where(support[y0:y1, x0:x1], 1.0, 200.0)
        path, _ = route_through_array(cost, (int(p0[1]) - y0, int(p0[0]) - x0), (int(p1[1]) - y0, int(p1[0]) - x0), fully_connected=True)
        return (np.array(path, np.float32)[1:-1, ::-1] + [x0, y0]).astype(np.float32)

    def link(p0, p1, key):
        """geometry of a join that is not a straight cut: route through the ink between the two ends"""
        if support is None or on_ink(np.float32([p0, p1])) >= min_support:
            return
        via[key] = route(p0, p1)

    for h, pl in ports.items():
        cand, bendc = [], []
        band, along = None, set()
        if parallels and hub_lab is not None and 4 <= len(pl) <= 24:
            x, y, w, hh, area = zstat[h]
            ys, xs = np.nonzero((zlab[y:y + hh, x:x + w] == h) & (hub_lab[y:y + hh, x:x + w] > 0))
            if len(xs) > 30:
                pts = np.c_[xs + x, ys + y].astype(np.float32)
                c0 = pts.mean(0)
                ev, evec = np.linalg.eigh(np.cov((pts - c0).T))
                u, vv = evec[:, 1], evec[:, 0]
                tt = (pts - c0) @ u
                half = (tt.max() - tt.min()) / 2
                c0 = c0 + u * (tt.max() + tt.min()) / 2
                if ev[0] > 0 and np.sqrt(ev[1] / ev[0]) >= 2.5 and half >= 10:
                    band = dict(c0=c0, u=u, vv=vv, half=half, bw=float(np.sqrt(12 * ev[0])))
                    # ends that travel along the run are matched as lanes below; the straight test cannot tell
                    # neighbouring lanes apart over the length of a run. Only lines crossing the run are joined straight.
                    along = {i for i in range(len(pl)) if pl[i][3] is None or abs(float(pl[i][3] @ u)) >= 0.6}
        for i in range(len(pl)):
            for j in range(i + 1, len(pl)):
                (ai, ei, pi, di), (aj, ej, pj, dj) = pl[i], pl[j]
                if ai == aj or (parent[ai] >= 0 and parent[ai] == parent[aj]):
                    continue
                if band is not None and (i in along or j in along):
                    # ... unless the one end points exactly at the other (a line crossing the run at a shallow angle)
                    if di is None or dj is None:
                        continue
                    vb = pj - pi
                    if max(abs(float(di[0] * vb[1] - di[1] * vb[0])), abs(float(dj[0] * vb[1] - dj[1] * vb[0]))) > max(3.0, 0.8 * r_junction):
                        continue
                v = pj - pi
                dist = float(np.linalg.norm(v))
                terms = []
                if di is not None and dj is not None:
                    terms.append(_ang(di, -dj))                      # bend between the two arms
                if dist > 3:
                    if di is not None: terms.append(_ang(di, v / dist))     # arm i points at port j
                    if dj is not None: terms.append(_ang(dj, -v / dist))    # arm j points at port i
                c = max(terms) if terms else 0.0
                if di is not None and dj is not None:
                    bendc.append((_ang(di, -dj), i, j))
                # the continuation must also land ON the other end, not on the line next to it (packed parallel lines)
                side = max(abs(float(di[0] * v[1] - di[1] * v[0])) if di is not None else 0.0,
                           abs(float(dj[0] * v[1] - dj[1] * v[0])) if dj is not None else 0.0)
                if side > lat_max:
                    c = 1e9
                if dist > 12 and support is not None:                # a long connection has to be drawn in ink
                    n = int(dist)
                    xs = np.clip(np.round(pi[0] + v[0] * np.arange(n + 1) / n).astype(int), 0, W - 1)
                    ys = np.clip(np.round(pi[1] + v[1] * np.arange(n + 1) / n).astype(int), 0, H - 1)
                    if support[ys, xs].mean() < min_support:
                        continue
                cand.append((c / max(min(1.0, 40.0 / max(dist, 1e-6)), 10.0 / max_angle), i, j))   # stricter when far apart
        cand.sort()
        used = set()

        def join(i, j, is_bend=False):
            used.update((i, j))
            partner[pl[i][:2]] = pl[j][:2]; partner[pl[j][:2]] = pl[i][:2]
            if is_bend:
                bent.add(pl[i][:2]); bent.add(pl[j][:2])

        for limit in [max_angle] + ([relaxed] if relaxed else []):
            for c, i, j in cand:
                if c <= limit and i not in used and j not in used:
                    join(i, j)
        left = [i for i in range(len(pl)) if i not in used]
        if band is not None:
            # a long thick blob is a run of lines drawn touching. Lines do not cross inside the run, so the ends that
            # travel along it are matched without crossings (like brackets): a line that joined the run later lies
            # outside the ones already in it and has to leave before them
            left = [i for i in left if i in along]
            if 2 <= len(left) <= 18:
                if True:
                    c0, u, vv, half, bw = band['c0'], band['u'], band['vv'], band['half'], band['bw']
                    pt = {i: float((pl[i][2] - c0) @ u) for i in range(len(pl))}
                    pv = {i: float((pl[i][2] - c0) @ vv) for i in range(len(pl))}
                    A = [i for i in left if pt[i] < -0.4 * half]; B = [i for i in left if pt[i] > 0.4 * half]
                    n_lines = max(len(pl) // 2, 1)
                    pairs, lanes = [], False
                    if len(A) == len(B) == len(left) // 2 and len(left) % 2 == 0 and bw <= 2.6 * n_lines * (w0 or bw):
                        pairs = list(zip(sorted(A, key=lambda i: pv[i]), sorted(B, key=lambda i: pv[i])))
                        lanes = True                                         # all enter at one end, leave at the other
                    else:
                        head = {}
                        for i in left:                                       # which way along the run does it travel?
                            d = pl[i][3]
                            head[i] = (1 if float(d @ u) > 0 else -1) if d is not None and abs(float(d @ u)) > 0.2 else (1 if pt[i] < 0 else -1)
                        order = sorted(left, key=lambda i: math.atan2(pv[i] / max(bw / 2, 1e-6), pt[i] / max(half, 1e-6)))

                        def wgt(a, b):
                            i, j = order[a], order[b]
                            if pl[i][0] == pl[j][0] or head[i] == head[j] or not alike(pl[i][0], pl[j][0]):
                                return None
                            if any(pl[q][3] is None or abs(float(pl[q][3] @ u)) < along_min for q in (i, j)):
                                return None                                  # a stub, or it meets the run nearly square on
                            lo, hi = (i, j) if head[i] > 0 else (j, i)       # lo travels +u, so it must come first
                            if pt[hi] - pt[lo] < max(2 * r_junction, 8):
                                return None
                            return 1.0 + 0.001 * (pt[hi] - pt[lo]) / max(2 * half, 1e-6)
                        pairs = [(order[a], order[b]) for a, b in _planar_matching(len(order), wgt)]
                    for i, j in pairs:
                        if not alike(pl[i][0], pl[j][0]):
                            continue
                        if lanes:                                            # run along the blob on this line's own side
                            rank = sum(1 for q in range(len(pl)) if pt[q] < 0 and pv[q] < pv[i])
                            off = (rank - (n_lines - 1) / 2) * bw / n_lines
                            a_, b_ = (i, j) if pt[i] < pt[j] else (j, i)
                            t0, t1 = max(pt[a_] + 6.0, -0.75 * half), min(pt[b_] - 6.0, 0.75 * half)   # only as far as its own ends
                            seg = np.float32([c0 + u * t0 + vv * off, c0 + u * t1 + vv * off])
                        else:                                                # stay on the side of the run it came in on
                            a_, b_ = (i, j) if pt[i] < pt[j] else (j, i)
                            side = np.sign(pv[a_] + pv[b_]) or 1.0     # the lane is where its two ends touch the run
                            off = (pv[a_] + pv[b_]) / 2 - side * 2.0
                            lead = min(6.0, 0.15 * (pt[b_] - pt[a_]))      # it is in its lane right where it joins
                            seg = np.float32([c0 + u * (pt[a_] + lead) + vv * off, c0 + u * (pt[b_] - lead) + vv * off])
                        ok = support is None
                        for shrink in (1.0, 0.5, 0.0):               # lane first, then nearer the middle of the run
                            if ok:
                                break
                            s2 = seg - np.outer((seg - c0) @ vv, vv) * (1 - shrink)
                            if on_ink(np.float32([pl[a_][2], s2[0], s2[1], pl[b_][2]])) >= min_support:
                                seg, ok = s2.astype(np.float32), True
                        if not ok:
                            seg = route(pl[a_][2], pl[b_][2])        # the run is not straight: follow the ink instead
                            way = np.concatenate([pl[a_][2][None], seg, pl[b_][2][None]])
                            if np.linalg.norm(np.diff(way, axis=0), axis=1).sum() > detour * np.linalg.norm(pl[b_][2] - pl[a_][2]) + 4:
                                continue                             # the ink between them goes a long way round: not one run
                        join(i, j)
                        bundled.add(pl[i][:2]); bundled.add(pl[j][:2])
                        via[pl[a_][:2]] = seg; via[pl[b_][:2]] = seg[::-1]
                    left = [i for i in range(len(pl)) if i not in used]
        if len(pl) == 2 and len(left) == 2 and pl[0][0] != pl[1][0]:       # a plain corner: same line going round a bend
            join(0, 1)
        elif bends and len(left) == 2 and pl[left[0]][0] != pl[left[1]][0] and alike(pl[left[0]][0], pl[left[1]][0]):
            b = [x for x in bendc if {x[1], x[2]} == set(left)]             # the two ends the straight joins left over
            if b and b[0][0] <= bend_max and np.linalg.norm(pl[left[0]][2] - pl[left[1]][2]) <= 6 * r_junction \
                    and min(len(paths[pl[left[0]][0]]), len(paths[pl[left[1]][0]])) >= 12:
                join(left[0], left[1], True)
        elif bends and len(pl) == 3 and len(left) == 3:                     # a bend with a branch, nothing straight
            b = sorted(x for x in bendc if alike(pl[x[1]][0], pl[x[2]][0]))
            if b and b[0][0] <= bend_y and (len(b) == 1 or b[1][0] - b[0][0] >= bend_margin):
                join(b[0][1], b[0][2], True)
        chords = [(pl[i][2], pl[j][2]) for i in range(len(pl)) for j in range(i + 1, len(pl)) if partner.get(pl[i][:2]) == pl[j][:2]]
        for i, (a, e, p, d) in enumerate(pl):                            # branch that ends here: touch the nearest through-line
            if i in used:
                continue
            best = None
            for p0, p1 in chords:
                u = p1 - p0
                t = float(np.clip(np.dot(p - p0, u) / max(np.dot(u, u), 1e-6), 0, 1))
                q = p0 + t * u
                if best is None or np.linalg.norm(q - p) < np.linalg.norm(best - p):
                    best = q
            if best is None and len(pl) >= 3:
                best = np.mean([x[2] for x in pl], axis=0)
            if best is not None:
                attach[(a, e)] = best.astype(np.float32)

    # a copy split out of a double-width run that found no partner at either end is not a second line: drop it
    # as long as a sibling did find one
    drop = set()
    fam = {}
    for a, pid in enumerate(parent):
        if pid >= 0:
            fam.setdefault(pid, []).append(a)
    for pid, members in fam.items():
        linked = [a for a in members if (a, 0) in partner or (a, 1) in partner]
        if linked:
            drop.update(a for a in members if a not in linked)
        else:
            drop.update(members[1:])
    for a in drop:
        attach.pop((a, 0), None); attach.pop((a, 1), None)

    if debug is not None:        # for spot checks: every join made and every branch end left alone
        hp = lambda h: int(max(zstat[h, cv2.CC_STAT_WIDTH], zstat[h, cv2.CC_STAT_HEIGHT]))
        seen_j = set()
        for (a, e), (b, f) in partner.items():
            if (b, f, a, e) in seen_j:
                continue
            seen_j.add((a, e, b, f))
            pa = paths[a] if e == 1 else paths[a][::-1]; pb = paths[b] if f == 0 else paths[b][::-1]
            debug.setdefault('bends' if (a, e) in bent else ('bundles' if (a, e) in bundled else 'joins'), []).append((pa[-40:], pb[:40], hp(ends_hub[a][e])))
        for h, pl in ports.items():
            for (a, e, p, d) in pl:
                if (a, e) not in partner and a not in drop:
                    arm = paths[a] if e == 1 else paths[a][::-1]
                    debug.setdefault('loose', []).append((arm[-40:], len(pl), hp(h)))
        for pid, members in fam.items():
            kept = [a for a in members if a not in drop]
            if len(kept) >= 2:
                debug.setdefault('doubles', []).append([paths[a] for a in kept])

    hub_px = lambda h: int(max(zstat[h, cv2.CC_STAT_WIDTH], zstat[h, cv2.CC_STAT_HEIGHT])) if h else 0
    out, seen = [], set(drop)
    for a0 in range(len(paths)):
        if a0 in seen:
            continue
        cur, guard = (a0, 0), 0                                           # walk back to the start of the chain
        while cur in partner and guard < 100000:
            nxt = partner[cur]
            cur = (nxt[0], 1 - nxt[1])
            guard += 1
            if cur[0] == a0:
                break
        a, e = cur
        coords, n_arms, n_hubs, n_bends, max_hub, max_join, par = [], 0, 0, 0, 0, 0.0, False
        if (a, e) in attach:
            coords.append(attach[(a, e)][None])
        while a not in seen:
            seen.add(a)
            p = paths[a] if e == 0 else paths[a][::-1]
            coords.append(p); n_arms += 1
            par = par or parent[a] >= 0
            nxt = partner.get((a, 1 - e))
            if nxt is None:
                if (a, 1 - e) in attach:
                    coords.append(attach[(a, 1 - e)][None])
                break
            n_hubs += 1
            n_bends += (a, 1 - e) in bent
            par = par or (a, 1 - e) in bundled
            if (a, 1 - e) in via and len(via[(a, 1 - e)]):
                coords.append(via[(a, 1 - e)])
            max_hub = max(max_hub, hub_px(ends_hub[a][1 - e]))
            q = paths[nxt[0]][0 if nxt[1] == 0 else -1]
            max_join = max(max_join, float(np.linalg.norm(q - p[-1])))
            a, e = nxt
        if not coords:
            continue
        xy = np.concatenate(coords)
        length = float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum())
        free = hub_at(xy[0]) == 0 or hub_at(xy[-1]) == 0
        if length < min_len and (free or n_arms == 1 and len(xy) < 4) and not par:
            continue
        out.append(dict(xy=xy + 0.5, n_arms=n_arms, n_hubs=n_hubs, n_bends=n_bends, parallel=par, max_hub_px=max_hub,
                        max_join_px=round(max_join, 1), length=length))
    return out


def strokes_raster(strokes, shape):
    out = np.zeros(shape, np.uint8)
    for s in strokes:
        cv2.polylines(out, [s['xy'].astype(np.int32)], False, 1, 1)
    return out.astype(bool)


def junction_remnants(sk, strokes, tol=3, min_px=6):
    """centre-line pixels that no stroke accounts for (inside junctions the strokes cut straight across, and a tangle
    may have no straight continuation at all). Returned as short polylines so that no traced ink is lost; they carry
    no claim about which line they belong to."""
    from .centerline import skeleton_polylines_cc
    sk = sk.astype(bool)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol + 1, 2 * tol + 1))
    left = sk & ~cv2.dilate(strokes_raster(strokes, sk.shape).astype(np.uint8), k).astype(bool)
    left = remove_small(left, min_px, connectivity=2)
    return [np.asarray(l.coords, np.float32) for l in skeleton_polylines_cc(left, min_px)] if left.sum() >= 2 else []


def trace(rgb, text_polys=None, valid=None, scale=None, screens=None, bends=True, parallels=True, debug=None, glyphs=True):
    """the whole chain on an image: ink mask (v3; v2 on sheets without printing screens) -> lettering removed ->
    centre-lines -> through-lines. Returns dict(mask, sk, strokes, remnants, scale, w0)."""
    from . import inkmask as LM, centerline as CL
    if screens is None:
        screens = LM.has_screens(rgb)
    m, scale, max_width = LM.ink_lines_v3(rgb, scale=scale, screens=screens, return_parts=True)
    if valid is not None:
        m &= valid
    if text_polys:
        m = LM.remove_text(m, text_polys)
    sk = remove_rungs(CL.centerlines(m, gap=14 if scale >= 4.5 else 8), max_len=int(round(2.2 * scale)) + 2)
    width = 2 * cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5) - 1
    if glyphs:
        sk = drop_glyphs(sk, max_size=int(round(5.5 * scale)), width=width)
    L, ch, p = LM.lab_parts(cv2.GaussianBlur(rgb, (0, 0), 0.6))
    cls = np.full(m.shape, 3, np.uint8)
    cls[LM.colour_strokes(rgb)] = 2
    cls[(L < p[0] - 45) & ((ch < 30) | (L < 15))] = 1
    wsk = width[skeletonize(m) & (cls == 1)]
    wsk = wsk[wsk >= 2]
    w0 = float(np.median(wsk)) if len(wsk) > 100 else None        # width of one black line as it appears in the mask
    st = build_strokes(sk, thick_blobs(m, max_width), r_junction=int(max(3, round(scale))), tail=int(max(12, 3.5 * scale)),
                       support=cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0, width=width,
                       w0=w0 if (screens and w0 and w0 >= 3) else None,     # double-width test only where it was checked
                       cls=cls, bends=bends, parallels=parallels, debug=debug)
    return dict(mask=m, sk=sk, strokes=st, remnants=junction_remnants(sk, st), scale=scale, w0=w0)


def ink_mask(rgb, valid=None, scale=None, screens=None):
    """first half of `trace` (the line preprocessing): the ink mask of the sheet, before lettering is removed.
    Returns (mask, scale, max_width); same calls as in `trace`."""
    from . import inkmask as LM
    if screens is None:
        screens = LM.has_screens(rgb)
    m, scale, max_width = LM.ink_lines_v3(rgb, scale=scale, screens=screens, return_parts=True)
    if valid is not None:
        m &= valid
    return m, scale, max_width


def trace_from_mask(rgb, m, scale, max_width, text_polys=None, screens=None, bends=True, parallels=True, debug=None,
                    glyphs=True):
    """second half of `trace` (the line extraction): lettering removed with the OCR boxes -> centre-lines ->
    through-lines. `m`, `scale`, `max_width` come from `ink_mask`; `screens` must be the same bool.
    Returns dict(mask, sk, strokes, remnants, scale, w0). The statements are those of `trace`, unchanged."""
    from . import inkmask as LM, centerline as CL
    if text_polys:
        m = LM.remove_text(m, text_polys)
    sk = remove_rungs(CL.centerlines(m, gap=14 if scale >= 4.5 else 8), max_len=int(round(2.2 * scale)) + 2)
    width = 2 * cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5) - 1
    if glyphs:
        sk = drop_glyphs(sk, max_size=int(round(5.5 * scale)), width=width)
    L, ch, p = LM.lab_parts(cv2.GaussianBlur(rgb, (0, 0), 0.6))
    cls = np.full(m.shape, 3, np.uint8)
    cls[LM.colour_strokes(rgb)] = 2
    cls[(L < p[0] - 45) & ((ch < 30) | (L < 15))] = 1
    wsk = width[skeletonize(m) & (cls == 1)]
    wsk = wsk[wsk >= 2]
    w0 = float(np.median(wsk)) if len(wsk) > 100 else None        # width of one black line as it appears in the mask
    st = build_strokes(sk, thick_blobs(m, max_width), r_junction=int(max(3, round(scale))), tail=int(max(12, 3.5 * scale)),
                       support=cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0, width=width,
                       w0=w0 if (screens and w0 and w0 >= 3) else None,     # double-width test only where it was checked
                       cls=cls, bends=bends, parallels=parallels, debug=debug)
    return dict(mask=m, sk=sk, strokes=st, remnants=junction_remnants(sk, st), scale=scale, w0=w0)
