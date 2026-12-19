"""Affine registration of each imaging round to the reference round on the DAPI channel.

A coarse translation is found on a downsampled image, then the shift of many
patches is measured by phase correlation and an affine transform is fitted with
RANSAC. The transform maps pixel (x, y) of a round to (x, y) of the reference round.
"""
import json
import os

import numpy as np
from skimage.measure import ransac
from skimage.registration import phase_cross_correlation
from skimage.transform import AffineTransform

from .config import as_float, channel, open_round, registered_rounds


def coarse_shift(ref, mov, downsample=8):
    """(dy, dx) such that a feature at p in `mov` sits at p + shift in `ref`."""
    a = as_float(ref[::downsample, ::downsample])
    b = as_float(mov[::downsample, ::downsample])
    h, w = min(a.shape[0], b.shape[0]), min(a.shape[1], b.shape[1])
    s, _, _ = phase_cross_correlation(a[:h, :w], b[:h, :w], normalization=None)
    return s * downsample


def patch_matches(ref, mov, patch=512, step=1000, min_std=15.0, coarse_downsample=8, upsample=4):
    """Matched point pairs (src in `mov`, dst in `ref`), as (N, 2) arrays of (x, y)."""
    H, W = ref.shape
    s0 = coarse_shift(ref, mov, coarse_downsample) if coarse_downsample else np.zeros(2)
    src, dst = [], []
    for y in range(patch, H - 2 * patch, step):
        for x in range(patch, W - 2 * patch, step):
            a = as_float(ref[y:y + patch, x:x + patch])
            if a.std() < min_std:
                continue
            my, mx = int(round(y - s0[0])), int(round(x - s0[1]))
            if my < 0 or mx < 0 or my + patch > mov.shape[0] or mx + patch > mov.shape[1]:
                continue
            b = as_float(mov[my:my + patch, mx:mx + patch])
            if b.std() < min_std:
                continue
            s, _, _ = phase_cross_correlation(a, b, upsample_factor=upsample, normalization=None)
            if np.abs(s).max() > patch / 4:
                continue
            dst.append((x + patch / 2, y + patch / 2))
            src.append((mx + patch / 2 - s[1], my + patch / 2 - s[0]))
    return np.array(src, float), np.array(dst, float)


def fit_affine(src, dst, residual_px=4.0, seed=0):
    if len(src) < 6:
        raise RuntimeError(f"only {len(src)} usable patches: not enough tissue signal to register")
    model, inliers = ransac((src, dst), AffineTransform, min_samples=3,
                            residual_threshold=residual_px, max_trials=2000, rng=seed)
    res = np.linalg.norm(model(src[inliers]) - dst[inliers], axis=1)
    stats = dict(n_patches=int(len(src)), n_inliers=int(inliers.sum()),
                 median_residual_px=float(np.median(res)), p90_residual_px=float(np.percentile(res, 90)))
    return model, stats


def register_all(cfg, log=print):
    p = cfg["registration"]
    ch = channel(cfg, p.get("channel", "DAPI"))
    ref_r = cfg["reference_round"]
    ref = open_round(cfg, ref_r)[ch]
    out = {str(ref_r): dict(matrix=np.eye(3).tolist(), reference=True)}
    for r in registered_rounds(cfg):
        if r == ref_r:
            continue
        mov = open_round(cfg, r)[ch]
        src, dst = patch_matches(ref, mov, patch=p["patch"], step=p["step"], min_std=p["min_std"],
                                 coarse_downsample=p["coarse_downsample"])
        model, stats = fit_affine(src, dst, p["ransac_residual_px"])
        cx, cy = ref.shape[1] / 2, ref.shape[0] / 2
        shift = model([[cx, cy]])[0] - (cx, cy)
        log(f"round {r}: {stats['n_inliers']}/{stats['n_patches']} patches, residual median "
            f"{stats['median_residual_px']:.2f} px, p90 {stats['p90_residual_px']:.2f} px, "
            f"shift at centre dx={shift[0]:.1f} dy={shift[1]:.1f}")
        out[str(r)] = dict(matrix=model.params.tolist(), **stats)
    path = os.path.join(cfg["output"], "registration.json")
    with open(path, "w") as fh:
        json.dump(out, fh, indent=1)
    return path


def load_transforms(cfg):
    path = os.path.join(cfg["output"], "registration.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found: run the 'register' step first")
    with open(path) as fh:
        d = json.load(fh)
    return {int(r): AffineTransform(matrix=np.array(v["matrix"])) for r, v in d.items()}
