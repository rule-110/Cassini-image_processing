"""Score a pipeline run on the synthetic dataset against its ground truth."""
import json
import os

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


def match_labels(pred, truth, iou=0.5):
    """Map predicted label -> truth label for pairs with IoU above `iou`."""
    both = (pred > 0) & (truth > 0)
    ov = pd.DataFrame({"p": pred[both], "t": truth[both]}).value_counts().rename("n").reset_index()
    ap = pd.Series(np.bincount(pred.ravel()))
    at = pd.Series(np.bincount(truth.ravel()))
    ov["iou"] = ov.n / (ap[ov.p].to_numpy() + at[ov.t].to_numpy() - ov.n)
    ov = ov[ov.iou > iou]
    return dict(zip(ov.p, ov.t)), float(ov.iou.mean()) if len(ov) else 0.0


def evaluate(demo_dir):
    import tifffile

    out = os.path.join(demo_dir, "output")
    truth_cells = tifffile.imread(os.path.join(demo_dir, "truth", "cells.tif"))
    pred_cells = tifffile.imread(os.path.join(out, "segmentation", "cell_labels.tif"))
    n_true, n_pred = len(np.unique(truth_cells)) - 1, len(np.unique(pred_cells)) - 1
    pmap, mean_iou = match_labels(pred_cells, truth_cells)
    res = dict(cells_true=n_true, cells_pred=n_pred, cell_recall=round(len(pmap) / n_true, 3),
               cell_precision=round(len(pmap) / max(n_pred, 1), 3), mean_iou_matched=round(mean_iou, 3))

    # registration: error of the fitted transform over the image
    with open(os.path.join(demo_dir, "truth", "transforms.json")) as fh:
        tt = {int(k): np.array(v) for k, v in json.load(fh).items()}
    with open(os.path.join(out, "registration.json")) as fh:
        ft = {int(k): np.array(v["matrix"]) for k, v in json.load(fh).items()}
    H, W = truth_cells.shape
    grid = np.array([[x, y, 1] for y in np.linspace(0, H, 9) for x in np.linspace(0, W, 9)])
    res["registration_max_error_px"] = round(max(
        float(np.linalg.norm((grid @ ft[r].T - grid @ tt[r].T)[:, :2], axis=1).max()) for r in ft), 3)

    # foci: detection recall/precision and assignment accuracy
    tf = pd.read_csv(os.path.join(demo_dir, "truth", "foci.csv"))
    rec, prec, correct, n_assign = [], [], 0, 0
    for g, t in tf.groupby("gene"):
        f = pd.read_csv(os.path.join(out, "assigned", f"{g}_round{t['round'].iloc[0]}_{t.dye.iloc[0]}.csv"))
        f = f[f.prominence_min >= 200]
        d, i = cKDTree(f[["x_ref_px", "y_ref_px"]].to_numpy()).query(t[["x_ref", "y_ref"]].to_numpy(),
                                                                      distance_upper_bound=2.5)
        hit = np.isfinite(d)
        rec.append(hit.mean())
        prec.append(len(np.unique(i[hit])) / max(len(f), 1))
        pred_cell = f.cell_id.to_numpy()[i[hit]]
        true_cell = t.cell_id.to_numpy()[hit]
        mapped = np.array([pmap.get(c, -1) if c > 0 else 0 for c in pred_cell])
        correct += int((mapped == true_cell).sum())
        n_assign += len(true_cell)
    res.update(foci_recall=round(float(np.mean(rec)), 3), foci_precision=round(float(np.mean(prec)), 3),
               foci_assignment_accuracy=round(correct / max(n_assign, 1), 3))

    # cell types from the count matrix
    m = pd.read_csv(os.path.join(out, "cell_by_gene_counts.csv"), index_col=0)
    types = pd.read_csv(os.path.join(demo_dir, "truth", "cell_types.csv")).set_index("cell_id").type
    order = ["GeneA", "GeneB", "GeneC", "GeneD"]
    m = m[[g for g in order if g in m.columns]]
    pred_type = m.to_numpy().argmax(1)
    true_type = np.array([types.get(pmap.get(c, -1), -1) for c in m.index])
    ok = true_type >= 0
    res["cell_type_accuracy"] = round(float((pred_type[ok] == true_type[ok]).mean()), 3)
    return res
