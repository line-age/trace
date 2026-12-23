"""Step 07: offset between the printed lines and the reference data (prompt kit v2h5, `tools/prep/offset.py`).

The georeferencing is never exact: the printed boundaries sit some pixels away from where the
reference data puts them, and the shift changes slowly across the sheet. This step measures it.

References: every support file from 01_inputs (lines in the map CRS), and the 1-degree
graticule (computed, not read). A reference the map does not print is rejected window by window.

1. Windows. Each reference line, in pixel coordinates, resampled every pixel, is cut into
   windows of length R, where R = the search radius (2% of the shorter side, C). (Windows of 2R
   leave too few straight windows on wiggly boundaries.) Only straight
   windows are kept (largest distance from the chord at most max(1.5 px, 1% of the window)): on
   a straight stretch the offset along the normal is well defined.
2. Profiles. For each window, the share of ink (02) at each offset o in [-R, R] along the normal,
   over the window's length. The best offset is the profile's peak, refined to a fraction of a
   pixel by a parabola through the peak and its neighbours.
3. Rejects, counted by reason:
   - edge: the peak is within 2 px of the search limit (the true line may be further);
   - weak: the peak is less than 4 robust sigmas (1.4826 MAD) above the profile's median;
   - ambiguous: a second peak, more than one stroke width (05) away, reaches 70% of the best;
   - broken: at the best offset, ink covers less than 30% of the window length;
   - outside: more than 10% of the window lies outside the map face (03).
4. Ink. Steps 2-3 run on all ink and on each colour's mask from 04 separately: a reference may be
   printed in a faint ink that stronger lines nearby would outvote (a grey boundary next to
   heavy black lines). The ink kept is: a matched one (6) with the most inlier windows, else the
   one with the lowest held-out error. All tries are recorded in offset.json.
5. Field. The offset is seen only along each window's normal n: n . shift(x, y) = o. shift is a
   polynomial in x and y of degree 0, 1 or 2, fitted by iteratively reweighted least squares
   (weights 1 / (1 + (r / 2.5 s)^2), s = robust sigma of the residuals). Every 5th window is held
   out; the degree with the lowest held-out median error is kept, then refitted on all windows.
   If the window directions nearly all agree (smallest / largest eigenvalue of sum n n^T below
   0.1), the shift across them is measured but the shift along them is not: one_direction=true.
6. Matched or not. A reference is matched when the held-out median error is at most twice the
   median width of the matched profile peaks (full width at half height above the profile
   median): the field then puts the line within one line width of the printed line's centre,
   on either side. An unprinted
   reference (a graticule the map does not print) still finds other lines, but they do not fit one
   smooth field, and the held-out error shows it. Shifted references are written only when
   matched. The shift is summarised at the accepted windows, not extrapolated beyond them.

Sign convention: shift = printed - reference, in pixels, +x east (column), +y south (row).

Writes 07_offset/: offset.json, windows.csv, <ref>_shifted.gpkg, montage_<ref>.jpg,
vectors_<ref>.jpg, step.json.

Changed from the kit: the support lines are read and the shifted lines written with geopandas (pyogrio) instead of
OGR; the 1-degree graticule is a reference only when the map's coordinates are in degrees (in a projected CRS the
kit's formula would put a line every metre); with no reference at all, offset.json lists none and says why. It runs
only when the run has a state or county file (`prep.steps_for`; the kit ran it on the graticule alone too), and
after 08_type, so that a failure here costs only the offsets. Everything else is the kit's.
"""
from __future__ import annotations

import csv

import geopandas as gpd
import numpy as np
from PIL import Image, ImageDraw
from shapely.geometry import LineString

from . import common as C


def to_px(gt, x, y):
    return (np.asarray(x) - gt[0]) / gt[1], (np.asarray(y) - gt[3]) / gt[5]


def to_geo(gt, c, r):
    return gt[0] + np.asarray(c) * gt[1], gt[3] + np.asarray(r) * gt[5]


def read_lines(gpkg, gt):
    out = []
    for g in gpd.read_file(gpkg, engine="pyogrio").geometry:
        if g is None or g.is_empty:
            continue
        for p in (g.geoms if hasattr(g, "geoms") else [g]):
            pts = np.asarray(p.coords)
            if len(pts) >= 2:
                c, r = to_px(gt, pts[:, 0], pts[:, 1])
                out.append(np.c_[c, r])
    return out


def graticule(info, step_deg):
    e = info["extent"]
    gt = info["geotransform"]
    lines = []
    for lon in np.arange(np.ceil(e["xmin"] / step_deg) * step_deg, e["xmax"], step_deg):
        ys = np.linspace(e["ymin"], e["ymax"], 50)
        c, r = to_px(gt, np.full_like(ys, lon), ys)
        lines.append(np.c_[c, r])
    for lat in np.arange(np.ceil(e["ymin"] / step_deg) * step_deg, e["ymax"], step_deg):
        xs = np.linspace(e["xmin"], e["xmax"], 50)
        c, r = to_px(gt, xs, np.full_like(xs, lat))
        lines.append(np.c_[c, r])
    return lines


def resample(line, step=1.0):
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    if d[-1] < step:
        return None
    s = np.arange(0, d[-1], step)
    return np.c_[np.interp(s, d, line[:, 0]), np.interp(s, d, line[:, 1])]


def windows(lines, Lw):
    for li, line in enumerate(lines):
        pts = resample(line)
        if pts is None:
            continue
        for s0 in range(0, len(pts) - Lw + 1, Lw):
            seg = pts[s0:s0 + Lw]
            a, b = seg[0], seg[-1]
            ch = b - a
            L = np.linalg.norm(ch)
            if L < 0.9 * (Lw - 1):
                continue
            t = ch / L
            n = np.array([-t[1], t[0]])
            dev = np.abs((seg - a) @ n).max()
            yield li, seg, n, dev


def basis(x, y, deg):
    cols = [np.ones_like(x)]
    if deg >= 1:
        cols += [x, y]
    if deg >= 2:
        cols += [x * x, x * y, y * y]
    return np.stack(cols, 1)


def fit_field(X, Y, N, O, deg, iters=10):
    B = basis(X, Y, deg)
    A = np.c_[N[:, :1] * B, N[:, 1:] * B]
    w = np.ones(len(O))
    coef = np.zeros(A.shape[1])
    for _ in range(iters):
        sw = np.sqrt(w)
        coef, *_ = np.linalg.lstsq(A * sw[:, None], O * sw, rcond=None)
        r = O - A @ coef
        s = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-6
        w = 1 / (1 + (r / (2.5 * s)) ** 2)
    return coef, w


def predict(coef, X, Y, deg):
    B = basis(X, Y, deg)
    k = B.shape[1]
    return B @ coef[:k], B @ coef[k:]


def run(ctx: C.Ctx):
    from ..raster import load_map
    label = ctx.label
    step = C.Step(ctx, "07_offset")
    d1 = C.step_dir(ctx, "01_inputs")
    info = C.read_json(C.need(d1 / "inputs.json", "01_inputs"))["map"]
    gt = info["geotransform"]
    ink = C.load_mask(C.need(C.step_dir(ctx, "02_ink") / "ink.npz", "02_ink"))
    face = C.load_mask(C.need(C.step_dir(ctx, "03_frame") / "face.npz", "03_frame"))
    H, W = ink.shape
    prof_p = C.step_dir(ctx, "05_scales") / "profile.json"
    stroke = 3
    if prof_p.exists():
        cols = C.read_json(prof_p)["colours"]
        wm = [max(c["width_modes"]) for c in cols if c["width_modes"] and max(c["width_modes"]) > 1]
        if wm:
            stroke = int(np.median(wm))
    step.param("stroke_px", stroke, "M", "median line width over colours with a stroke mode above 1 px (05)")

    R = step.param("search_px", int(round(0.02 * min(H, W))), "C", "search radius: 2% of the shorter side")
    Lw = R
    z_min = step.param("z_min", 4.0, "R", "peak above the profile median, in robust sigmas")
    amb = step.param("ambiguous_ratio", 0.7, "R", "second peak / best peak")
    cont = step.param("min_continuity", 0.3, "R", "ink share along the window at the best offset")
    out_max = step.param("max_outside_face", 0.1, "R", "share of the window outside the map face")
    holdout = step.param("holdout_every", 5, "R", "every n-th accepted window is held out to choose the degree")
    weak_dir = step.param("one_direction_ratio", 0.1, "R", "eigenvalue ratio of sum n n^T below which "
                                                            "only one shift direction is measured")
    grat = step.param("graticule_deg", 1.0, "C", "candidate graticule interval; unprinted lines are rejected")

    crs = load_map(ctx.map).crs
    refs = {}
    for g in sorted(d1.glob("support_*.gpkg")):
        refs[g.stem.replace("support_", "")] = read_lines(g, gt)
    if crs.is_geographic:
        refs["graticule"] = graticule(info, grat)

    offs = np.arange(-R, R + 1)
    result = dict(label=label, sign="shift = printed - reference, px, +x east, +y south", search_px=R,
                  window_px=Lw, references={})
    if not refs:
        result["note"] = ("no reference: no state or county file was given, and the map's coordinates are not in "
                          "degrees (no graticule)")
    rows_csv = []
    rgb = None
    labels_p = C.step_dir(ctx, "04_colours") / "labels.npy"
    masks = {"all ink": ink}
    if labels_p.exists():
        labels = np.load(labels_p)
        for c in C.read_json(C.step_dir(ctx, "04_colours") / "clusters.json")["colours"]:
            masks[f"colour {c['id']} {c['rgb_hex']}"] = labels == c["id"]
        del labels

    def run(name, lines, ink):
        """Windows, profiles and field for one reference on one ink mask."""
        reasons = dict(edge=0, weak=0, ambiguous=0, broken=0, outside=0, curved=0)
        acc = []
        for li, seg, n, dev in windows(lines, Lw):
            if dev > max(1.5, 0.01 * Lw):
                reasons["curved"] += 1
                continue
            P = seg[:, None, :] + offs[None, :, None] * n[None, None, :]
            ci = np.round(P[..., 0]).astype(int)
            ri = np.round(P[..., 1]).astype(int)
            inside = (ci >= 0) & (ci < W) & (ri >= 0) & (ri < H)
            cc, rr = np.clip(ci, 0, W - 1), np.clip(ri, 0, H - 1)
            centre_in = inside[:, R]
            if (~centre_in).mean() > out_max or (~face[rr[:, R], cc[:, R]]).mean() > out_max:
                reasons["outside"] += 1
                continue
            v = ink[rr, cc] & inside
            prof = v.mean(0)
            k = int(np.argmax(prof))
            med = np.median(prof)
            s = 1.4826 * np.median(np.abs(prof - med)) + 1e-3
            z = (prof[k] - med) / s
            far = np.abs(offs - offs[k]) > stroke
            second = prof[far].max() if far.any() else 0
            if abs(offs[k]) >= R - 2:
                reasons["edge"] += 1
                continue
            if z < z_min:
                reasons["weak"] += 1
                continue
            if second > amb * prof[k]:
                reasons["ambiguous"] += 1
                continue
            if prof[k] < cont:
                reasons["broken"] += 1
                continue
            y0, y1, y2 = prof[k - 1], prof[k], prof[k + 1]
            den = y0 - 2 * y1 + y2
            sub = 0.5 * (y0 - y2) / den if den < 0 else 0.0
            o = offs[k] + float(np.clip(sub, -0.5, 0.5))
            half = med + (prof[k] - med) / 2
            lo_ = k
            while lo_ > 0 and prof[lo_ - 1] >= half:
                lo_ -= 1
            hi_ = k
            while hi_ < len(prof) - 1 and prof[hi_ + 1] >= half:
                hi_ += 1
            cx, cy = seg.mean(0)
            acc.append((cx, cy, n[0], n[1], o, z, prof[k], li, hi_ - lo_ + 1))
        rec = dict(windows_accepted=len(acc), rejected=reasons)
        if len(acc) < 10:
            rec["field"] = None
            rec["note"] = "fewer than 10 accepted windows: no field"
            return rec, None
        A = np.array(acc)
        X = (A[:, 0] - W / 2) / (W / 2)
        Y = (A[:, 1] - H / 2) / (H / 2)
        N, O = A[:, 2:4], A[:, 4]
        ho = np.arange(len(A)) % holdout == holdout - 1
        errs = {}
        for deg in (0, 1, 2):
            need_n = 2 * basis(np.zeros(1), np.zeros(1), deg).shape[1]
            if (~ho).sum() < 3 * need_n:
                continue
            coef, _ = fit_field(X[~ho], Y[~ho], N[~ho], O[~ho], deg)
            sx, sy = predict(coef, X[ho], Y[ho], deg)
            errs[deg] = float(np.median(np.abs(O[ho] - (N[ho, 0] * sx + N[ho, 1] * sy))))
        deg = min(errs, key=errs.get)
        coef, w = fit_field(X, Y, N, O, deg)
        sx, sy = predict(coef, X, Y, deg)
        resid = O - (N[:, 0] * sx + N[:, 1] * sy)
        M = (N * w[:, None]).T @ N
        ev = np.linalg.eigvalsh(M)
        ratio = float(ev[0] / ev[1])
        fb = C.read_json(C.step_dir(ctx, "03_frame") / "layout.json")["face_bbox"]
        gx, gy = np.meshgrid(np.linspace(fb[0], fb[2], 9) / (W / 2) - 1, np.linspace(fb[1], fb[3], 5) / (H / 2) - 1)
        fx, fy = predict(coef, gx.ravel(), gy.ravel(), deg)
        mag = np.hypot(sx, sy)
        peak_w = float(np.median(A[:, 8]))
        matched = errs[deg] <= 2 * peak_w
        rec.update(field=dict(degree=deg, heldout_median_abs_err_px=errs, coef_x=coef[:len(coef) // 2],
                              coef_y=coef[len(coef) // 2:], coords="x=(col-W/2)/(W/2), y=(row-H/2)/(H/2)"),
                   residual_median_abs_px=float(np.median(np.abs(resid))),
                   inlier_share=float((w > 0.5).mean()),
                   one_direction=ratio < weak_dir, direction_eigen_ratio=ratio,
                   matched=bool(matched), peak_width_px=peak_w,
                   shift_at_windows_px=dict(median=float(np.median(mag)), p90=float(np.percentile(mag, 90)),
                                            max=float(mag.max())),
                   observed_offset_median_abs_px=float(np.median(np.abs(O))))
        return rec, dict(acc=acc, coef=coef, deg=deg, w=w, resid=resid, gx=gx, gy=gy, fx=fx, fy=fy,
                         matched=matched)

    for name, lines in refs.items():
        tries = {}
        for mname, mk in masks.items():
            rec, fit = run(name, lines, mk)
            tries[mname] = (rec, fit)
            f = rec.get("field")
            step.log(f"  {name} on {mname}: {rec['windows_accepted']} windows" +
                     (f", held-out {f['heldout_median_abs_err_px'][f['degree']]:.2f} px, matched={rec['matched']}"
                      if f else ""))
        # best ink: matched first; among matched, the most inlier windows (more evidence; a small
        # sample can show a low held-out error by chance); among unmatched, the lowest error
        def key(m):
            rec, fit = tries[m]
            if fit is None:
                return (2, 1e9)
            if rec["matched"]:
                return (0, -rec["inlier_share"] * rec["windows_accepted"])
            return (1, rec["field"]["heldout_median_abs_err_px"][rec["field"]["degree"]])
        best = min(tries, key=key)
        rec, fit = tries[best]
        rec["ink"] = best
        rec["tried"] = {m: dict(windows=t[0]["windows_accepted"],
                                heldout_px=(t[0]["field"]["heldout_median_abs_err_px"][t[0]["field"]["degree"]]
                                            if t[1] is not None else None),
                                matched=t[0].get("matched")) for m, t in tries.items()}
        result["references"][name] = rec
        if fit is None:
            step.log(f"{name}: no field on any ink")
            continue
        acc, coef, deg, w, resid = fit["acc"], fit["coef"], fit["deg"], fit["w"], fit["resid"]
        gx, gy, fx, fy, matched = fit["gx"], fit["gy"], fit["fx"], fit["fy"], fit["matched"]
        step.log(f"{name}: best on {best}: degree {deg}, held-out {rec['field']['heldout_median_abs_err_px'][deg]:.2f} px, "
                 f"shift at windows median {rec['shift_at_windows_px']['median']:.1f} px, "
                 f"one_direction={rec['one_direction']}, matched={matched} (peak width {rec['peak_width_px']:.0f} px)")
        for a, rsd, ww in zip(acc, resid, w):
            rows_csv.append((name, round(a[0], 1), round(a[1], 1), round(a[2], 3), round(a[3], 3), round(a[4], 2),
                             round(a[5], 1), round(a[6], 2), round(float(rsd), 2), round(float(ww), 2)))

        # shifted reference (written only when matched; check images always)
        outp = step.dir / f"{name}_shifted.gpkg"
        outp.unlink(missing_ok=True)
        shifted, geoms = [], []
        for i, line in enumerate(lines):
            xn, yn = (line[:, 0] - W / 2) / (W / 2), (line[:, 1] - H / 2) / (H / 2)
            dx, dy = predict(coef, xn, yn, deg)
            sl = np.c_[line[:, 0] + dx, line[:, 1] + dy]
            shifted.append(sl)
            gx_, gy_ = to_geo(gt, sl[:, 0], sl[:, 1])
            geoms.append(LineString(np.c_[gx_, gy_]))
        if matched:
            gpd.GeoDataFrame(dict(ref_index=np.arange(len(geoms))), geometry=geoms, crs=crs).to_file(
                outp, layer="lines", driver="GPKG", engine="pyogrio")

        # check images
        if rgb is None:
            rgb = C.read_rgb(ctx.map)
        pick = np.linspace(0, len(acc) - 1, min(12, len(acc))).astype(int)
        S = 2 * R + 60
        tiles = []
        for j in pick:
            cx, cy = int(acc[j][0]), int(acc[j][1])
            r0, c0 = max(0, cy - S // 2), max(0, cx - S // 2)
            crop = Image.fromarray(rgb[r0:r0 + S, c0:c0 + S].copy())
            d = ImageDraw.Draw(crop)
            line, sl = lines[acc[j][7]], shifted[acc[j][7]]
            d.line([(x - c0, y - r0) for x, y in line], fill=(255, 0, 0), width=1)
            d.line([(x - c0, y - r0) for x, y in sl], fill=(0, 200, 255), width=1)
            d.text((3, 3), f"o={acc[j][4]:.1f}", fill=(255, 0, 200))
            tiles.append(crop.resize((S, S)))
        cols_n = 4
        mont = Image.new("RGB", (cols_n * (S + 4), ((len(tiles) + cols_n - 1) // cols_n) * (S + 4)), "white")
        for t_i, t in enumerate(tiles):
            mont.paste(t, ((t_i % cols_n) * (S + 4), (t_i // cols_n) * (S + 4)))
        tag = "" if matched else "_UNMATCHED"
        mont.save(step.dir / f"montage_{name}{tag}.jpg", quality=90)
        img, sc = C.downscale(Image.fromarray(rgb), 2000)
        d = ImageDraw.Draw(img)
        ex = step.param("vector_exaggeration", 10, "C", "arrows on the vector overview are drawn this many times longer")
        for a, ww in zip(acc, w):
            ox, oy = a[2] * a[4], a[3] * a[4]
            colr = (255, 0, 200) if ww > 0.5 else (150, 150, 150)
            d.line([(a[0] * sc, a[1] * sc), ((a[0] + ex * ox) * sc, (a[1] + ex * oy) * sc)], fill=colr, width=2)
        for gx_, gy_, fx_, fy_ in zip(gx.ravel(), gy.ravel(), fx, fy):
            px, py = (gx_ + 1) * W / 2, (gy_ + 1) * H / 2
            d.line([(px * sc, py * sc), ((px + ex * fx_) * sc, (py + ex * fy_) * sc)], fill=(0, 160, 0), width=3)
        img.save(step.dir / f"vectors_{name}{tag}.jpg", quality=88)

    with open(step.dir / "windows.csv", "w", newline="") as f:
        wcsv = csv.writer(f)
        wcsv.writerow(["reference", "col", "row", "nx", "ny", "offset_px", "z", "continuity", "residual_px",
                       "weight"])
        wcsv.writerows(rows_csv)
    C.write_json(step.dir / "offset.json", result)
    step.result("references", {k: v["windows_accepted"] for k, v in result["references"].items()})
    step.finish()
