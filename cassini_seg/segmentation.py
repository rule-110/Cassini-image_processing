"""Tiled Cellpose segmentation.

Two modes:
- nuclei: Cellpose on DAPI, nuclei expanded by a fixed distance to approximate cells.
- cyto:   Cellpose on a cell-body channel (membrane/cytoplasm marker, or several
          combined) together with DAPI. Nuclei are segmented as well and each cell
          is linked to the nucleus it overlaps most.
"""
import os

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.measure import regionprops_table
from skimage.segmentation import expand_labels


def background_level(dapi, offset=50):
    """Tiles whose DAPI 99.5th percentile is below this are treated as empty and skipped."""
    return float(np.percentile(np.asarray(dapi[::64, ::64]), 60) + offset)


class CellChannel:
    """One source of cell-body signal, read tile by tile in the reference frame.

    `transform` maps this round's (x, y) to reference (x, y); None means identity.
    Signal is smoothed, scaled to [0, 1] with whole-image percentiles, optionally
    inverted (e.g. autofluorescent neuropil where cell bodies appear dark) and weighted.
    """

    def __init__(self, image, transform=None, invert=False, sigma=2.0, weight=1.0):
        self.image, self.transform = image, transform
        self.invert, self.sigma, self.weight = invert, sigma, weight
        sample = ndi.gaussian_filter(np.asarray(image[::16, ::16], np.float32), sigma / 16)
        self.lo, self.hi = np.percentile(sample, [1, 99.5])

    def _read(self, ya, yb, xa, xb):
        if self.transform is None:
            return np.asarray(self.image[ya:yb, xa:xb], np.float32)
        inv = np.linalg.inv(self.transform.params)
        corners = np.array([[xa, ya, 1], [xb, ya, 1], [xa, yb, 1], [xb, yb, 1]], float) @ inv.T
        H, W = self.image.shape
        sx0, sy0 = max(0, int(corners[:, 0].min()) - 4), max(0, int(corners[:, 1].min()) - 4)
        sx1, sy1 = min(W, int(corners[:, 0].max()) + 5), min(H, int(corners[:, 1].max()) + 5)
        out_shape = (yb - ya, xb - xa)
        if sx1 <= sx0 or sy1 <= sy0:
            return np.full(out_shape, self.lo, np.float32)
        sub = np.asarray(self.image[sy0:sy1, sx0:sx1], np.float32)
        a = inv
        # output (row, col) of the tile -> input (row, col) of `sub`
        matrix = np.array([[a[1, 1], a[1, 0]], [a[0, 1], a[0, 0]]])
        offset = np.array([a[1, 0] * xa + a[1, 1] * ya + a[1, 2] - sy0,
                           a[0, 0] * xa + a[0, 1] * ya + a[0, 2] - sx0])
        return ndi.affine_transform(sub, matrix, offset, output_shape=out_shape, order=1, cval=self.lo)

    def tile(self, ya, yb, xa, xb):
        t = ndi.gaussian_filter(self._read(ya, yb, xa, xb), self.sigma) if self.sigma else self._read(ya, yb, xa, xb)
        v = np.clip((t - self.lo) / (self.hi - self.lo + 1e-9), 0, 1)
        return self.weight * (1 - v if self.invert else v)


def make_model(model, gpu=True):
    """A built-in Cellpose model name (cyto3, nuclei, ...) or the path of a custom-trained model."""
    from cellpose import models

    if os.path.exists(str(model)):
        return models.CellposeModel(gpu=gpu, pretrained_model=str(model))
    return models.CellposeModel(gpu=gpu, model_type=model)


def _tiled_cellpose(shape, get_input, channels, model_type, diameter, tile, overlap, gpu, bbox,
                    keep_tile, log, eval_kw=None):
    """Run Cellpose on overlapping tiles; a mask belongs to the tile whose core holds its centroid."""
    H, W = shape
    Y0, Y1, X0, X1 = bbox if bbox else (0, H, 0, W)
    model = make_model(model_type, gpu)
    eval_kw = {k: v for k, v in (eval_kw or {}).items() if v is not None}
    labels = np.zeros((H, W), np.uint32)
    next_id = 1
    for y in range(Y0, Y1, tile):
        for x in range(X0, X1, tile):
            ty1, tx1 = min(Y1, y + tile), min(X1, x + tile)
            ya, yb, xa, xb = max(0, y - overlap), min(H, ty1 + overlap), max(0, x - overlap), min(W, tx1 + overlap)
            if not keep_tile(ya, yb, xa, xb):
                continue
            img = get_input(ya, yb, xa, xb)
            kw = dict(channel_axis=0) if img.ndim == 3 else {}
            mask = model.eval(img, diameter=diameter, channels=channels, **kw, **eval_kw)[0]
            if mask.max() == 0:
                continue
            p = pd.DataFrame(regionprops_table(mask, properties=("label", "centroid")))
            cy, cx = p["centroid-0"] + ya, p["centroid-1"] + xa
            keep = p.label[(cy >= y) & (cy < ty1) & (cx >= x) & (cx < tx1)].to_numpy()
            lut = np.zeros(mask.max() + 1, np.uint32)
            lut[keep] = np.arange(next_id, next_id + len(keep), dtype=np.uint32)
            next_id += len(keep)
            new, sub = lut[mask], labels[ya:yb, xa:xb]
            free = (new > 0) & (sub == 0)
            sub[free] = new[free]
        log(f"  tiles y={y}: {next_id - 1} objects")
    return relabel(labels)


def _dapi_gate(dapi, skip_below):
    level = background_level(dapi) if skip_below is None else skip_below
    return lambda ya, yb, xa, xb: np.percentile(np.asarray(dapi[ya:yb, xa:xb]), 99.5) >= level


def segment_nuclei(dapi, model_type="cyto3", diameter=24, tile=2048, overlap=128, gpu=True,
                   bbox=None, skip_below=None, log=print, eval_kw=None):
    return _tiled_cellpose(dapi.shape, lambda ya, yb, xa, xb: np.asarray(dapi[ya:yb, xa:xb]), [0, 0],
                           model_type, diameter, tile, overlap, gpu, bbox, _dapi_gate(dapi, skip_below), log,
                           eval_kw)


def cell_input(dapi, sources, ya, yb, xa, xb):
    """(2, Y, X) Cellpose input: combined cell-body signal and DAPI."""
    cyto = np.max([s.tile(ya, yb, xa, xb) for s in sources], axis=0)
    return np.stack([cyto, np.asarray(dapi[ya:yb, xa:xb], np.float32)])


def segment_cells(dapi, sources, model_type="cyto3", diameter=36, tile=2048, overlap=128, gpu=True,
                  bbox=None, skip_below=None, log=print, eval_kw=None):
    """Cellpose with a cell-body channel (max of `sources`, list of CellChannel) and DAPI as nuclei."""
    return _tiled_cellpose(dapi.shape, lambda *b: cell_input(dapi, sources, *b), [1, 2], model_type, diameter,
                           tile, overlap, gpu, bbox, _dapi_gate(dapi, skip_below), log, eval_kw)


def relabel(labels):
    u = np.unique(labels)
    lut = np.zeros(int(u.max()) + 1, np.uint32)
    lut[u] = np.arange(len(u), dtype=np.uint32)
    return lut[labels]


def expand_to_cells(nuclei, distance_px):
    return expand_labels(nuclei, distance_px)


def nucleus_of_cell(nuclei, cells):
    """For each cell, the nucleus covering most of its pixels (0 if none) and the overlap in px."""
    both = (nuclei > 0) & (cells > 0)
    pairs = pd.DataFrame({"cell_id": cells[both], "nucleus_id": nuclei[both]})
    if pairs.empty:
        return pd.DataFrame(columns=["cell_id", "nucleus_id", "overlap_px"])
    ov = pairs.value_counts().rename("overlap_px").reset_index()
    return ov.sort_values("overlap_px", ascending=False).drop_duplicates("cell_id")


def drop_cells_without_nucleus(cells, nuclei, min_overlap_px=20):
    link = nucleus_of_cell(nuclei, cells)
    good = link.cell_id[link.overlap_px >= min_overlap_px].to_numpy()
    lut = np.zeros(int(cells.max()) + 1, np.uint32)
    lut[good] = good
    return relabel(lut[cells])


def cell_table(nuclei, cells, pixel_um):
    c = pd.DataFrame(regionprops_table(cells, properties=("label", "centroid", "area")))
    c.columns = ["cell_id", "y_px", "x_px", "cell_area_px"]
    n = pd.DataFrame(regionprops_table(nuclei, properties=("label", "area")))
    n.columns = ["nucleus_id", "nucleus_area_px"]
    link = nucleus_of_cell(nuclei, cells)[["cell_id", "nucleus_id"]]
    t = c.merge(link, on="cell_id", how="left").merge(n, on="nucleus_id", how="left")
    t["nucleus_id"] = t.nucleus_id.fillna(0).astype(int)
    t["nucleus_area_px"] = t.nucleus_area_px.fillna(0).astype(int)
    t["x_um"], t["y_um"] = t.x_px * pixel_um, t.y_px * pixel_um
    t["cell_area_um2"] = t.cell_area_px * pixel_um ** 2
    t["nucleus_area_um2"] = t.nucleus_area_px * pixel_um ** 2
    return t
