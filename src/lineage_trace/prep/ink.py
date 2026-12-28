"""Step 02: paper colour and ink.

Ported from the prompt kit v2h5 (`tools/prep/ink.py`): reads the run's `prep/` folder (`common.Ctx`).

1. Global paper colour: lightness L* = mode of the L* histogram; a*, b* = medians of the pixels
   near that lightness.
2. First ink estimate: colour distance (delta E 76) to the global paper above a threshold set from
   the paper's own noise: the paper peak of the distance histogram plus 5 sigma, sigma from the
   peak's half width at half maximum.
3. Local paper colour: a Gaussian-weighted mean of the non-ink pixels only (normalised
   convolution), so fading, yellowing and stains are followed. Where fewer than 5% of the nearby
   weight is paper (inside a large fill), the global paper colour is used.
4. Ink = distance to the local paper above a threshold set the same way as in 2.

Writes 02_ink/: ink.npz (mask), strength.npy (uint8 delta E to local paper, clipped at 255),
drop.npy (uint8, 2 x lightness drop below local paper, clipped), paper_small.npz (the local
paper colour on a coarse grid), check images, step.json.
"""

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from . import common as C


def run(ctx):
    step = C.Step(ctx, "02_ink")
    d1 = C.step_dir(ctx, "01_inputs")
    fill = C.load_mask(C.need(d1 / "fill.npz", "inspect_inputs.py"))
    valid = ~fill
    rgb = C.read_rgb(ctx.map)
    H, W = valid.shape
    lab = C.rgb_to_lab(rgb)
    L = lab[..., 0]

    rng = np.random.default_rng(0)
    n_sample = step.param("sample_pixels", 2_000_000, "C", "random valid pixels used for histograms")
    vy, vx = np.nonzero(valid[::4, ::4])
    pick = rng.choice(len(vy), size=min(n_sample, len(vy)), replace=False)
    sy, sx = vy[pick] * 4, vx[pick] * 4
    sL = L[sy, sx]

    # 1. global paper
    h, e = np.histogram(sL, bins=200, range=(0, 100))
    paper_L = float(e[np.argmax(h)] + 0.25)
    near = np.abs(sL - paper_L) < 2
    paper = np.array([paper_L, np.median(lab[sy[near], sx[near], 1]), np.median(lab[sy[near], sx[near], 2])],
                     np.float32)
    step.result("paper_lab_global", paper)

    # 2. first ink estimate
    k_sigma = step.param("k_sigma", 5.0, "R", "ink starts this many paper-noise sigmas above the paper peak")
    d0s = np.linalg.norm(lab[sy, sx] - paper, axis=1)
    thr0, peak0, sig0 = C.hwhm_threshold(d0s, bins=np.arange(0, 120.5, 0.5), k_sigma=k_sigma)
    step.result("global_threshold", dict(threshold=thr0, paper_peak=peak0, paper_sigma=sig0))
    d0 = np.linalg.norm(lab - paper, axis=2)
    ink0 = valid & (d0 > thr0)
    del d0

    # 3. local paper by normalised convolution on a coarse grid
    f = step.param("grid_factor", max(1, int(round(min(H, W) / 800))), "C",
                   "the local paper colour is computed on a grid this many times coarser")
    sigma_px = step.param("paper_sigma_px", round(0.02 * min(H, W), 1), "R",
                          "2% of the shorter side: wider than strokes and letters, narrower than fading and stains")
    min_paper = step.param("min_paper_weight", 0.05, "R", "below this share of paper nearby, use the global paper")
    h2, w2 = H // f, W // f
    paper_px = (valid & ~ink0)[:h2 * f, :w2 * f]
    wsum = paper_px.reshape(h2, f, w2, f).sum((1, 3)).astype(np.float32)
    small = np.empty((h2, w2, 3), np.float32)
    wb = ndi.gaussian_filter(wsum, sigma_px / f)
    for c in range(3):
        v = np.where(paper_px, lab[:h2 * f, :w2 * f, c], 0).reshape(h2, f, w2, f).sum((1, 3)).astype(np.float32)
        small[..., c] = ndi.gaussian_filter(v, sigma_px / f) / np.maximum(wb, 1e-6)
    share = wb / ndi.gaussian_filter(np.full_like(wsum, f * f), sigma_px / f)
    low = share < min_paper
    small[low] = paper
    step.result("local_paper_fallback_share", float(low.mean()))
    np.savez_compressed(step.dir / "paper_small.npz", lab=small, factor=f, shape=np.array([H, W]))

    # 4. distance to local paper, in row chunks
    strength = np.zeros((H, W), np.float32)
    drop = np.zeros((H, W), np.float32)
    for r0 in range(0, H, 1024):
        r1 = min(H, r0 + 1024)
        pl = C.paper_rows(small, r0, r1, H, W)
        strength[r0:r1] = np.linalg.norm(lab[r0:r1] - pl, axis=2)
        drop[r0:r1] = pl[..., 0] - lab[r0:r1, :, 0]
    strength[~valid] = 0
    drop[~valid] = 0
    ds = strength[sy, sx]
    thr, peak, sig = C.hwhm_threshold(ds, bins=np.arange(0, 120.5, 0.5), k_sigma=k_sigma)
    ink = valid & (strength > thr)
    step.result("local_threshold", dict(threshold=thr, paper_peak=peak, paper_sigma=sig))
    step.result("ink_fraction_of_valid", float(ink.sum() / valid.sum()))
    step.log(f"paper Lab {np.round(paper, 1).tolist()}, ink threshold dE {thr:.1f} "
             f"(paper peak {peak:.1f}, sigma {sig:.2f}); ink {ink.sum() / valid.sum():.1%} of valid pixels")

    C.save_mask(step.dir / "ink.npz", ink)
    np.save(step.dir / "strength.npy", np.clip(np.round(strength), 0, 255).astype(np.uint8))
    np.save(step.dir / "drop.npy", np.clip(np.round(2 * drop), 0, 255).astype(np.uint8))

    # check images: ink overview (max-pooled so thin lines survive) and one native crop pair
    p = max(1, int(np.ceil(W / 2500)))
    hp, wp = H // p, W // p
    pooled = ink[:hp * p, :wp * p].reshape(hp, p, wp, p).max((1, 3))
    ov = np.full((hp, wp, 3), 255, np.uint8)
    ov[pooled] = (0, 0, 0)
    ov[fill[:hp * p:p, :wp * p:p]] = (200, 220, 255)
    Image.fromarray(ov).save(step.dir / "ink_overview.png")
    B = min(800, H, W)  # the kit used 800 px; a smaller sheet has no such block (same result on any larger sheet)
    dens = ink[:H // B * B, :W // B * B].reshape(H // B, B, W // B, B).mean((1, 3))
    target = np.percentile(dens[dens > 0], 90) if (dens > 0).any() else 0.0
    bi = np.unravel_index(np.argmin(np.abs(dens - target)), dens.shape)
    r0, c0 = bi[0] * B, bi[1] * B
    pair = np.full((B, 2 * B + 10, 3), 255, np.uint8)
    pair[:, :B] = rgb[r0:r0 + B, c0:c0 + B]
    pair[:, B + 10:][ink[r0:r0 + B, c0:c0 + B]] = (0, 0, 0)
    Image.fromarray(pair).save(step.dir / f"check_scan_vs_ink_c{c0}_r{r0}.png")
    step.finish()

