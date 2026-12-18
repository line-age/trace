"""Centre-lines: ink mask -> one-pixel skeleton (spurs pruned, small gaps bridged) -> polylines."""
import numpy as np, cv2
from skimage.morphology import skeletonize
from .inkmask import remove_small


def prune(skel, min_branch=6, rounds=2):
    """remove short spurs of a skeleton"""
    from skan import Skeleton, summarize
    sk = skel.copy()
    for _ in range(rounds):
        if sk.sum() < 2:
            break
        S = Skeleton(sk)
        df = summarize(S, separator='-')
        kill = df[(df['branch-type'] == 1) & (df['branch-distance'] < min_branch)].index
        if len(kill) == 0:
            break
        for i in kill:
            rc = S.path_coordinates(i).astype(int)
            deg = S.degrees[S.path(i)]
            for (r, c), d in zip(rc, deg):
                if d <= 2:
                    sk[r, c] = False
        sk = skeletonize(sk)
    return sk


def bridge_gaps(skel, gap=14, max_angle=35, tail=8):
    """join line ends that face each other across a short gap (dashes, breaks at crossings / removed labels).
    skel: bool skeleton raster. Returns skeleton with straight bridges drawn in."""
    from scipy.spatial import cKDTree
    s = skel.astype(np.uint8)
    nb = cv2.filter2D(s, -1, np.ones((3, 3), np.float32)) * s
    ends = np.argwhere(nb == 2)                      # (row, col) of pixels with exactly one neighbour
    if len(ends) < 2:
        return skel
    n, lab = cv2.connectedComponents(s, connectivity=8)
    dirs = np.zeros((len(ends), 2), np.float32)
    H, W = s.shape
    for i, (r, c) in enumerate(ends):                # outward direction = end minus centroid of the last `tail` px
        r0, r1, c0, c1 = max(r - tail, 0), min(r + tail + 1, H), max(c - tail, 0), min(c + tail + 1, W)
        loc = np.argwhere(lab[r0:r1, c0:c1] == lab[r, c]) + [r0, c0]
        v = np.array([r, c], np.float32) - loc.mean(0)
        dirs[i] = v / (np.linalg.norm(v) + 1e-6)
    out = s.copy()
    cos_lim = np.cos(np.radians(max_angle))
    pairs = sorted(cKDTree(ends).query_pairs(gap), key=lambda p: np.linalg.norm(ends[p[0]] - ends[p[1]]))
    used = set()
    for i, j in pairs:
        if i in used or j in used:
            continue
        v = (ends[j] - ends[i]).astype(np.float32)
        d = np.linalg.norm(v)
        if d < 1.5:
            continue
        v /= d
        if lab[tuple(ends[i])] == lab[tuple(ends[j])] and d < 6:
            continue
        if np.dot(dirs[i], v) >= cos_lim and np.dot(dirs[j], -v) >= cos_lim:
            cv2.line(out, tuple(int(x) for x in ends[i][::-1]), tuple(int(x) for x in ends[j][::-1]), 1, 1)
            used.add(i); used.add(j)
    return out.astype(bool)


def centerlines(mask, min_len=15, prune_len=6, gap=0, max_angle=35):
    """mask -> pruned skeleton (+ optional gap bridging) as a bool raster"""
    sk = skeletonize(remove_small(mask.astype(bool), int(min_len)))
    if prune_len:
        sk = prune(sk, prune_len)
    if gap:
        sk = bridge_gaps(sk, gap, max_angle)
    return remove_small(sk, int(min_len), connectivity=2)


def skeleton_polylines_cc(sk, min_len=15, simplify=1.0):
    """skeleton -> polylines, dropping whole connected pieces shorter than min_len instead of single branches:
    in busy areas the stretch between two crossings is often shorter than min_len and must not be thrown away."""
    from skan import Skeleton
    from shapely.geometry import LineString
    sk = sk.astype(bool)
    if sk.sum() < 2:
        return []
    n, lab, stats, _ = cv2.connectedComponentsWithStats(sk.astype(np.uint8), connectivity=8)
    small = np.isin(lab, np.where(stats[:, cv2.CC_STAT_AREA] < min_len)[0])
    sk = sk & ~small
    S = Skeleton(sk)
    out = []
    for i in range(S.n_paths):
        rc = S.path_coordinates(i)
        if len(rc) >= 2:
            out.append(LineString(np.c_[rc[:, 1] + 0.5, rc[:, 0] + 0.5]).simplify(simplify))
    return out
