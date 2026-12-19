"""Segmentation quality control: summary metrics and overlay previews.

Useful when trying a new cell marker: look at `segmentation/qc/preview_*.png`
(cell outlines red, nuclei cyan, marker grey, DAPI blue) and `metrics.json`.
"""
import json
import os

import numpy as np
from skimage.segmentation import find_boundaries


def _scale(a, lo, hi):
    return (np.clip((np.asarray(a, np.float32) - lo) / (hi - lo + 1e-9), 0, 1) * 255).astype(np.uint8)


def tissue_mask(objects, radius):
    """Area within `radius` px of objects, holes closed; padded so image borders do not erode it."""
    from scipy import ndimage as ndi

    pad = 2 * radius
    m = np.pad(objects, pad, mode="edge")
    m = ndi.binary_closing(ndi.binary_dilation(m, iterations=radius), iterations=radius)
    return m[pad:-pad, pad:-pad]


def metrics(nuclei, cells, table, pixel_um, n_before_filter=None):
    area = table.cell_area_um2
    linked = table[table.nucleus_id > 0]
    small = cells[::8, ::8] > 0
    tissue = tissue_mask(nuclei[::8, ::8] > 0, 10)
    nuc_ids = np.unique(nuclei[nuclei > 0])
    nuc_in_cell = np.unique(nuclei[(nuclei > 0) & (cells > 0)])
    m = dict(
        n_nuclei=int(len(nuc_ids)),
        n_cells=int(len(table)),
        n_cells_before_nucleus_filter=None if n_before_filter is None else int(n_before_filter),
        frac_nuclei_inside_a_cell=round(float(len(nuc_in_cell) / max(len(nuc_ids), 1)), 3),
        frac_cells_with_nucleus=round(float(len(linked) / max(len(table), 1)), 3),
        cell_area_um2_quantiles={q: round(float(np.percentile(area, q)), 1) for q in (5, 25, 50, 75, 95)} if len(area) else {},
        median_nucleus_to_cell_area=round(float((linked.nucleus_area_px / linked.cell_area_px).median()), 3)
        if len(linked) else None,
        frac_tissue_covered_by_cells=round(float(small.sum() / max(tissue.sum(), 1)), 3),
    )
    return m


def previews(path_prefix, dapi, nuclei, cells, table, sources=None, n=4, win=512, bbox=None):
    """Write `n` overlay PNGs of the windows with the most cells."""
    from skimage import io

    H, W = cells.shape
    Y0, Y1, X0, X1 = bbox if bbox else (0, H, 0, W)
    if len(table) == 0:
        return []
    gy = ((table.y_px - Y0) // win).astype(int)
    gx = ((table.x_px - X0) // win).astype(int)
    best = table.groupby([gy, gx]).size().sort_values(ascending=False).index[:n]
    d_lo, d_hi = np.percentile(np.asarray(dapi[::32, ::32]), [1, 99.8])
    paths = []
    for i, (by, bx) in enumerate(best):
        ya, xa = Y0 + by * win, X0 + bx * win
        yb, xb = min(H, ya + win), min(W, xa + win)
        d = _scale(dapi[ya:yb, xa:xb], d_lo, d_hi)
        if sources:
            g = (np.max([s.tile(ya, yb, xa, xb) for s in sources], axis=0) * 255).clip(0, 255).astype(np.uint8)
        else:
            g = d
        rgb = np.stack([g, g, np.maximum(g, d)], -1)
        rgb[find_boundaries(nuclei[ya:yb, xa:xb])] = (60, 220, 255)
        rgb[find_boundaries(cells[ya:yb, xa:xb])] = (255, 60, 60)
        p = f"{path_prefix}_{i + 1}_y{ya}_x{xa}.png"
        io.imsave(p, rgb, check_contrast=False)
        paths.append(p)
    return paths


def run(out_dir, dapi, nuclei, cells, table, pixel_um, sources=None, n_before_filter=None, bbox=None):
    qc = os.path.join(out_dir, "qc")
    os.makedirs(qc, exist_ok=True)
    m = metrics(nuclei, cells, table, pixel_um, n_before_filter)
    m["previews"] = [os.path.basename(p) for p in previews(os.path.join(qc, "preview"), dapi, nuclei, cells,
                                                            table, sources, bbox=bbox)]
    with open(os.path.join(qc, "metrics.json"), "w") as fh:
        json.dump(m, fh, indent=1)
    return m
