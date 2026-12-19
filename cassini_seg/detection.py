"""Spot (focus) detection equivalent to FIJI 'Find Maxima' with a prominence threshold.

Maxima are found with h-maxima at a low base prominence. Each maximum is then
tagged with the highest prominence of a ladder at which it still exists
(`prominence_min`), so any threshold on the ladder can be applied afterwards
without re-running detection.
"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.morphology import h_maxima


def _maxima(t, h):
    m = h_maxima(t, h)
    lab, n = ndi.label(m, structure=np.ones((3, 3)))
    if n == 0:
        return np.empty((0, 2))
    c = np.array(ndi.center_of_mass(m, lab, range(1, n + 1)))
    return np.rint(c[:, ::-1])  # (x, y); plateaus -> centroid


def detect_tile(img, y0, y1, x0, x1, base=60, ladder=(90, 125, 150, 200, 300, 500),
                overlap=64, match_radius=2.1):
    H, W = img.shape
    ya, yb, xa, xb = max(0, y0 - overlap), min(H, y1 + overlap), max(0, x0 - overlap), min(W, x1 + overlap)
    t = np.asarray(img[ya:yb, xa:xb])
    empty = np.empty((0, 4))
    if int(t.max()) - int(t.min()) < base:
        return empty
    pts = _maxima(t, base)
    if len(pts) == 0:
        return empty
    prom = np.full(len(pts), base)
    for h in ladder:
        q = _maxima(t, h)
        if len(q) == 0:
            break
        d, _ = cKDTree(q).query(pts, distance_upper_bound=match_radius)
        prom[np.isfinite(d)] = h
    xi, yi = pts[:, 0].astype(int), pts[:, 1].astype(int)
    gx, gy = xi + xa, yi + ya
    keep = (gy >= y0) & (gy < y1) & (gx >= x0) & (gx < x1)  # tile core only: no duplicates
    return np.c_[gx[keep], gy[keep], t[yi, xi][keep], prom[keep]]


def detect(img, base=60, ladder=(90, 125, 150, 200, 300, 500), tile=2048, overlap=64,
           match_radius=2.1, workers=8, bbox=None):
    """Return (N, 4) array: x, y, peak intensity, prominence_min. `bbox` = (y0, y1, x0, x1)."""
    H, W = img.shape
    Y0, Y1, X0, X1 = bbox if bbox else (0, H, 0, W)
    Y0, X0, Y1, X1 = max(0, Y0), max(0, X0), min(H, Y1), min(W, X1)
    jobs = [(y, min(Y1, y + tile), x, min(X1, x + tile))
            for y in range(Y0, Y1, tile) for x in range(X0, X1, tile)]

    def run(j):
        return detect_tile(img, *j, base=base, ladder=ladder, overlap=overlap, match_radius=match_radius)

    with ThreadPoolExecutor(workers) as ex:
        res = [r for r in ex.map(run, jobs) if len(r)]
    return np.vstack(res) if res else np.empty((0, 4))
