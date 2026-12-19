"""Command-line entry point: cassini-seg {register,detect,segment,assign,run} --config CONFIG."""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd

from . import assignment, detection, qc, registration, segmentation
from .config import channel, foci_path, iter_panel, load_config, open_round, parse_roi, threshold

FOCI_COLS = ["gene", "round", "dye", "x_px", "y_px", "intensity", "prominence_min"]


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def step_register(cfg, args):
    log("registration (DAPI, affine) ...")
    log(f"wrote {registration.register_all(cfg, log=log)}")


def step_detect(cfg, args):
    d = cfg["detection"]
    transforms = registration.load_transforms(cfg) if args.roi else None
    summary = []
    for r, dye, gene in iter_panel(cfg, args.rounds):
        path = foci_path(cfg, gene, r, dye)
        if os.path.exists(path) and not args.overwrite:
            log(f"skip {gene} round {r} {dye} (exists)")
            df = pd.read_csv(path)
        else:
            t0 = time.time()
            img = open_round(cfg, r)[channel(cfg, dye)]
            bbox = assignment.bbox_in_round(transforms[r], args.roi, *img.shape) if args.roi else None
            D = detection.detect(img, base=d["base_prominence"], ladder=tuple(d["ladder"]), tile=d["tile"],
                                 overlap=d["overlap"], match_radius=d["match_radius_px"],
                                 workers=d["workers"], bbox=bbox)
            df = pd.DataFrame({"gene": gene, "round": r, "dye": dye, "x_px": D[:, 0].astype(int),
                               "y_px": D[:, 1].astype(int), "intensity": D[:, 2].astype(int),
                               "prominence_min": D[:, 3].astype(int)})[FOCI_COLS]
            df.to_csv(path + ".tmp", index=False)
            os.replace(path + ".tmp", path)
            log(f"{gene} round {r} {dye}: {len(df)} maxima "
                f"({(df.prominence_min >= threshold(cfg, gene, dye)).sum()} above threshold), {time.time() - t0:.0f}s")
        levels = [d["base_prominence"]] + list(d["ladder"])
        summary.append(dict(gene=gene, round=r, dye=dye,
                            **{f"n_prom_ge_{h}": int((df.prominence_min >= h).sum()) for h in levels}))
    pd.DataFrame(summary).to_csv(os.path.join(cfg["output"], "detection_summary.csv"), index=False)


def step_segment(cfg, args):
    import tifffile

    s = cfg["segmentation"]
    out = os.path.join(cfg["output"], "segmentation")
    os.makedirs(out, exist_ok=True)
    ref_r = cfg["reference_round"]
    dapi = open_round(cfg, ref_r)[channel(cfg, "DAPI")]
    mode = s.get("mode", "nuclei")
    common = dict(tile=s["tile"], overlap=s["overlap"], gpu=s["gpu"], bbox=args.roi, log=log)
    n = s["nuclei"]
    log(f"nuclei: cellpose {n['model']} on DAPI, diameter {n['diameter_px']} px ...")
    nuclei = segmentation.segment_nuclei(dapi, model_type=n["model"], diameter=n["diameter_px"],
                                         eval_kw=_eval_kw(n), **common)
    sources, n_before = None, None
    log(f"{nuclei.max()} nuclei")
    if mode == "nuclei":
        expand_px = n["expand_um"] / cfg["pixel_size_um"]
        cells = segmentation.expand_to_cells(nuclei, expand_px)
    elif mode == "cyto":
        c = s["cyto"]
        transforms = registration.load_transforms(cfg)
        sources = []
        for src in c["channels"]:
            r = int(src["round"])
            img = open_round(cfg, r)[channel(cfg, src["channel"])]
            sources.append(segmentation.CellChannel(img, None if r == ref_r else transforms[r],
                                                    invert=src.get("invert", False), sigma=src.get("sigma", 2.0),
                                                    weight=src.get("weight", 1.0)))
        log(f"cells: cellpose {c['model']} on {len(sources)} cell channel(s) + DAPI, diameter {c['diameter_px']} px ...")
        cells = segmentation.segment_cells(dapi, sources, model_type=c["model"], diameter=c["diameter_px"],
                                           eval_kw=_eval_kw(c), **common)
        n_before = int(cells.max())
        log(f"{n_before} cells")
        if c.get("require_nucleus", True):
            cells = segmentation.drop_cells_without_nucleus(cells, nuclei, c.get("min_nucleus_overlap_px", 20))
            log(f"{cells.max()} cells contain a nucleus")
        if c.get("expand_um", 0):
            cells = segmentation.expand_to_cells(cells, c["expand_um"] / cfg["pixel_size_um"])
    else:
        raise ValueError(f"segmentation.mode must be 'nuclei' or 'cyto', not {mode!r}")
    kw = dict(compression="zlib", tile=(1024, 1024))
    tifffile.imwrite(os.path.join(out, "nuclei_labels.tif"), nuclei, **kw)
    tifffile.imwrite(os.path.join(out, "cell_labels.tif"), cells, **kw)
    table = segmentation.cell_table(nuclei, cells, cfg["pixel_size_um"])
    table.to_csv(os.path.join(out, "cells.csv"), index=False)
    with open(os.path.join(out, "params.json"), "w") as fh:
        json.dump(dict(s, roi=args.roi), fh, indent=1)
    m = qc.run(out, dapi, nuclei, cells, table, cfg["pixel_size_um"], sources, n_before, bbox=args.roi)
    log(f"QC: {m['n_cells']} cells, {m['frac_nuclei_inside_a_cell']:.0%} of nuclei inside a cell, "
        f"median cell area {m['cell_area_um2_quantiles'].get(50)} um2 -> {os.path.join(out, 'qc')}")


def _eval_kw(section):
    return {k: section.get(k) for k in ("flow_threshold", "cellprob_threshold")}


def step_assign(cfg, args):
    import tifffile

    seg = os.path.join(cfg["output"], "segmentation")
    nuclei = tifffile.imread(os.path.join(seg, "nuclei_labels.tif"))
    cells = tifffile.imread(os.path.join(seg, "cell_labels.tif"))
    transforms = registration.load_transforms(cfg)
    px = cfg["pixel_size_um"]
    # chance level: fraction of tissue covered by cells (tissue = closed neighbourhood of nuclei)
    small = cells[::16, ::16] > 0
    chance = float(small.sum() / max(qc.tissue_mask(small, 6).sum(), 1))
    counts, stats = {}, []
    for r, dye, gene in iter_panel(cfg, args.rounds):
        df = pd.read_csv(foci_path(cfg, gene, r, dye))
        xr, yr = assignment.to_reference(transforms[r], df.x_px.to_numpy(), df.y_px.to_numpy())
        df["x_ref_px"], df["y_ref_px"] = xr.round(2), yr.round(2)
        df["x_um"], df["y_um"] = (xr * px).round(3), (yr * px).round(3)
        if args.roi:
            y0, y1, x0, x1 = args.roi
            df = df[(yr >= y0) & (yr < y1) & (xr >= x0) & (xr < x1)].copy()
        df["nucleus_id"] = assignment.lookup(nuclei, df.x_ref_px.to_numpy(), df.y_ref_px.to_numpy())
        df["cell_id"] = assignment.lookup(cells, df.x_ref_px.to_numpy(), df.y_ref_px.to_numpy())
        path = foci_path(cfg, gene, r, dye, kind="assigned")
        df.to_csv(path + ".tmp", index=False)
        os.replace(path + ".tmp", path)
        th = threshold(cfg, gene, dye)
        sel = df[df.prominence_min >= th]
        counts[gene] = sel[sel.cell_id > 0].groupby("cell_id").size()
        st = dict(gene=gene, round=r, dye=dye, threshold=th, n_foci=len(sel),
                  frac_in_nucleus=round(float((sel.nucleus_id > 0).mean()), 3) if len(sel) else np.nan,
                  frac_in_cell=round(float((sel.cell_id > 0).mean()), 3) if len(sel) else np.nan,
                  chance_frac_in_cell=round(chance, 3))
        stats.append(st)
        log(f"{gene:8s} round {r} {dye:7s} n={st['n_foci']} in cell {st['frac_in_cell']} (chance {chance:.2f})")
    ids = pd.read_csv(os.path.join(seg, "cells.csv")).cell_id
    m = pd.DataFrame(counts).reindex(ids).fillna(0).astype(int)
    m.index.name = "cell_id"
    m.to_csv(os.path.join(cfg["output"], "cell_by_gene_counts.csv"))
    pd.DataFrame(stats).to_csv(os.path.join(cfg["output"], "assignment_stats.csv"), index=False)
    low = [s["gene"] for s in stats if s["frac_in_cell"] < chance + 0.1]
    if low:
        log(f"WARNING: foci of {', '.join(low)} are barely enriched in cells: check registration/thresholds")


STEPS = {"register": step_register, "detect": step_detect, "segment": step_segment, "assign": step_assign}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="cassini-seg", description=__doc__)
    ap.add_argument("step", choices=list(STEPS) + ["run", "make-demo", "evaluate-demo"])
    ap.add_argument("--config", help="pipeline YAML config (not needed for make-demo)")
    ap.add_argument("--out", default="demo", help="make-demo: folder for the synthetic dataset")
    ap.add_argument("--roi", type=parse_roi, help="y0,y1,x0,x1 in reference-round pixels (for testing)")
    ap.add_argument("--rounds", type=lambda s: [int(v) for v in s.split(",")], help="e.g. 0,1,2")
    ap.add_argument("--overwrite", action="store_true", help="redo detection even if output exists")
    args = ap.parse_args(argv)
    if args.step == "make-demo":
        from .synthetic import make_demo
        log(f"synthetic dataset written; run it with:  cassini-seg run --config {make_demo(args.out)}")
        return
    if args.step == "evaluate-demo":
        from .evaluate import evaluate
        print(json.dumps(evaluate(args.out), indent=1))
        return
    if not args.config:
        ap.error("--config is required")
    cfg = load_config(args.config)
    for name in (list(STEPS) if args.step == "run" else [args.step]):
        STEPS[name](cfg, args)
    log("done")


if __name__ == "__main__":
    main()
