"""Synthetic Cassini-like dataset with a membrane marker and known ground truth.

Writes, in `out/`:
  images/demo_round_{0,1,2}.tif   CYX uint16, channels [Cy5, Cy3, DAPI, Membrane]
      rounds 0 and 1: RNA foci (2 genes each) + DAPI
      round 2:        membrane marker + DAPI (as an antibody/marker round would be)
  truth/cells.tif                 ground-truth cell labels (reference frame = round 0)
  truth/foci.csv                  every simulated focus with its gene and true cell
  truth/transforms.json           true affine of each round (round px -> round-0 px)
  demo.yaml                       pipeline config for this dataset

Each round other than 0 is imaged with a small rotation and shift, as real rounds are.
Cells belong to one of four types; type k expresses gene k strongly.
"""
import json
import os

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

GENES = {0: {"Cy5": "GeneA", "Cy3": "GeneB"}, 1: {"Cy5": "GeneC", "Cy3": "GeneD"}}
CH = {"Cy5": 0, "Cy3": 1, "DAPI": 2, "Membrane": 3}
ROUND_TRANSFORMS = {1: (0.4, 14.0, -9.0), 2: (-0.6, -11.0, 17.0)}  # degrees, tx, ty (round -> reference)


def _affine(deg, tx, ty):
    a = np.deg2rad(deg)
    return np.array([[np.cos(a), -np.sin(a), tx], [np.sin(a), np.cos(a), ty], [0, 0, 1]])


def _to_round(ref_img, T):
    """Image of a round whose pixel p shows reference pixel T(p)."""
    m = np.array([[T[1, 1], T[1, 0]], [T[0, 1], T[0, 0]]])
    return ndi.affine_transform(ref_img, m, offset=(T[1, 2], T[0, 2]), order=1, mode="nearest")


def _cells(size, spacing, radius, rng):
    g = np.arange(spacing / 2, size, spacing)
    seeds = np.array([(x, y) for y in g for x in g]) + rng.uniform(-spacing / 3, spacing / 3, (len(g) ** 2, 2))
    seeds = seeds[rng.random(len(seeds)) > 0.12]  # some empty space
    yy, xx = np.mgrid[:size, :size]
    d, i = cKDTree(seeds).query(np.c_[xx.ravel(), yy.ravel()])
    # irregular cell size: per-cell radius
    r = rng.uniform(0.75, 1.1, len(seeds)) * radius
    lab = np.where(d < r[i], i + 1, 0).reshape(size, size).astype(np.uint32)
    return seeds, lab


def make_demo(out, size=1536, seed=0):
    rng = np.random.default_rng(seed)
    os.makedirs(os.path.join(out, "images"), exist_ok=True)
    os.makedirs(os.path.join(out, "truth"), exist_ok=True)
    import tifffile

    seeds, cells = _cells(size, spacing=40, radius=21, rng=rng)
    n = len(seeds)
    cell_type = rng.integers(0, 4, n)

    # DAPI: elliptical nuclei near each seed
    yy, xx = np.mgrid[:size, :size]
    dapi = np.zeros((size, size), np.float32)
    nuclei = np.zeros((size, size), np.uint32)
    for k, (x, y) in enumerate(seeds):
        a, b, th = rng.uniform(6, 9), rng.uniform(5, 8), rng.uniform(0, np.pi)
        x0, y0 = int(x) - 12, int(y) - 12
        sy, sx = slice(max(0, y0), min(size, y0 + 25)), slice(max(0, x0), min(size, x0 + 25))
        u, v = xx[sy, sx] - x, yy[sy, sx] - y
        e = ((u * np.cos(th) + v * np.sin(th)) / a) ** 2 + ((-u * np.sin(th) + v * np.cos(th)) / b) ** 2 <= 1
        e &= cells[sy, sx] == k + 1
        dapi[sy, sx][e] = rng.uniform(900, 1600)
        nuclei[sy, sx][e] = k + 1
    dapi = ndi.gaussian_filter(dapi, 1.2) + ndi.gaussian_filter(rng.normal(0, 1, dapi.shape), 3) * 60

    # membrane: cell boundaries
    from skimage.segmentation import find_boundaries
    memb = find_boundaries(cells, mode="inner").astype(np.float32) * rng.uniform(600, 1200)
    memb = ndi.gaussian_filter(memb, 1.3) * 3 + ndi.gaussian_filter((cells > 0).astype(np.float32), 2) * 60

    # foci: type k expresses gene k at ~18 copies, other genes at ~1; plus 10 % extracellular foci
    genes = [(r, dye, g) for r in GENES for dye, g in GENES[r].items()]
    idx = [np.argwhere(cells == k + 1) for k in range(n)]
    rows = []
    for k in range(n):
        if len(idx[k]) == 0:
            continue
        for gi, (r, dye, g) in enumerate(genes):
            m = rng.poisson(18 if cell_type[k] == gi else 1)
            for y, x in idx[k][rng.integers(0, len(idx[k]), m)]:
                rows.append((g, r, dye, x, y, k + 1))
    outside = np.argwhere(cells == 0)
    for _ in range(len(rows) // 10):
        r, dye, g = genes[rng.integers(0, len(genes))]
        y, x = outside[rng.integers(0, len(outside))]
        rows.append((g, r, dye, x, y, 0))
    foci = pd.DataFrame(rows, columns=["gene", "round", "dye", "x_ref", "y_ref", "cell_id"])
    foci["amplitude"] = rng.uniform(400, 1500, len(foci))
    # remove foci closer than 3 px to another focus of the same gene (they would merge)
    keep = np.ones(len(foci), bool)
    for g, d in foci.groupby("gene"):
        p = d[["x_ref", "y_ref"]].to_numpy(float)
        for i, j in cKDTree(p).query_pairs(3.0):
            keep[d.index[j]] = False
    foci = foci[keep].reset_index(drop=True)

    def noise(shape):
        return rng.normal(0, 12, shape).astype(np.float32)

    def spots(sel):
        img = np.zeros((size, size), np.float32)
        np.add.at(img, (sel.y_ref.to_numpy(), sel.x_ref.to_numpy()), sel.amplitude.to_numpy())
        return ndi.gaussian_filter(img, 1.1) * (2 * np.pi * 1.1 ** 2)

    truth_T = {0: np.eye(3)}
    for r in (0, 1, 2):
        T = np.eye(3) if r == 0 else _affine(*ROUND_TRANSFORMS[r])
        truth_T[r] = T
        chans = np.zeros((4, size, size), np.float32)
        for dye in ("Cy5", "Cy3"):
            if r in GENES:
                chans[CH[dye]] = spots(foci[(foci["round"] == r) & (foci.dye == dye)])
        chans[CH["DAPI"]] = dapi
        if r == 2:
            chans[CH["Membrane"]] = memb
        img = np.stack([_to_round(c, T) if r else c for c in chans]) + 200
        img = np.stack([c + noise(c.shape) for c in img])
        tifffile.imwrite(os.path.join(out, "images", f"demo_round_{r}.tif"),
                         np.clip(img, 0, 65535).astype(np.uint16), photometric="minisblack")

    tifffile.imwrite(os.path.join(out, "truth", "cells.tif"), cells)
    tifffile.imwrite(os.path.join(out, "truth", "nuclei.tif"), nuclei)
    foci.to_csv(os.path.join(out, "truth", "foci.csv"), index=False)
    pd.DataFrame({"cell_id": np.arange(1, n + 1), "type": cell_type}).to_csv(
        os.path.join(out, "truth", "cell_types.csv"), index=False)
    with open(os.path.join(out, "truth", "transforms.json"), "w") as fh:
        json.dump({r: T.tolist() for r, T in truth_T.items()}, fh, indent=1)

    cfg = DEMO_CONFIG.format(images=os.path.join(os.path.abspath(out), "images"),
                             output=os.path.join(os.path.abspath(out), "output"))
    path = os.path.join(out, "demo.yaml")
    with open(path, "w") as fh:
        fh.write(cfg)
    return path


DEMO_CONFIG = """# synthetic demo: 2 RNA rounds + 1 membrane-marker round
images:
  pattern: "{images}/demo_round_{{round}}.tif"
output: "{output}"
pixel_size_um: 0.3
channels: {{Cy5: 0, Cy3: 1, DAPI: 2, Membrane: 3}}
reference_round: 0
registration: {{channel: DAPI, patch: 256, step: 250, min_std: 15, coarse_downsample: 4, ransac_residual_px: 3}}
detection: {{base_prominence: 60, ladder: [90, 125, 150, 200, 300, 500], match_radius_px: 2.1, tile: 1024, overlap: 64, workers: 4}}
thresholds:
  default: {{Cy5: 200, Cy3: 200}}
segmentation:
  mode: cyto
  tile: 2048
  overlap: 128
  gpu: true
  nuclei: {{model: nuclei, diameter_px: 15, expand_um: 3.0}}
  cyto:
    model: cyto3
    diameter_px: 42
    require_nucleus: true
    min_nucleus_overlap_px: 20
    expand_um: 0
    channels:
      - {{round: 2, channel: Membrane, sigma: 1}}
panel:
  0: {{Cy5: GeneA, Cy3: GeneB}}
  1: {{Cy5: GeneC, Cy3: GeneD}}
"""
