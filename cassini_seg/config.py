"""Configuration loading and image access."""
import glob
import os

import numpy as np
import yaml


def load_config(path):
    with open(path) as fh:
        cfg = yaml.safe_load(fh)
    cfg["panel"] = {int(r): dict(v) for r, v in cfg["panel"].items()}
    cfg.setdefault("reference_round", 0)
    os.makedirs(cfg["output"], exist_ok=True)
    return cfg


def round_file(cfg, r):
    files = cfg["images"].get("files") or {}
    if r in files or str(r) in files:  # explicit file, e.g. a marker imaged separately
        return files.get(r, files.get(str(r)))
    pattern = cfg["images"]["pattern"].format(round=r)
    files = [f for f in sorted(glob.glob(pattern)) if not os.path.basename(f).startswith("._")]
    if len(files) != 1:
        raise FileNotFoundError(f"round {r}: expected one file matching {pattern!r}, found {len(files)}")
    return files[0]


def open_round(cfg, r):
    """Return a (C, Y, X) array for a round, memory-mapped when the TIFF allows it."""
    import tifffile

    f = round_file(cfg, r)
    try:
        arr = tifffile.memmap(f, mode="r")
    except ValueError:  # compressed or tiled TIFF: load into memory
        arr = tifffile.imread(f)
    if arr.ndim != 3:
        raise ValueError(f"{f}: expected a CYX image, got shape {arr.shape}")
    return arr


def channel(cfg, name):
    return cfg["channels"][name]


def threshold(cfg, gene, dye):
    th = cfg["thresholds"]
    return th.get("genes", {}).get(gene, th["default"][dye])


def iter_panel(cfg, rounds=None):
    """Yield (round, dye, gene) for every probe in the panel."""
    for r in sorted(cfg["panel"]):
        if rounds is not None and r not in rounds:
            continue
        for dye, gene in cfg["panel"][r].items():
            yield r, dye, gene


def parse_roi(text):
    """'y0,y1,x0,x1' -> tuple of ints (reference-round pixel coordinates)."""
    if not text:
        return None
    y0, y1, x0, x1 = (int(v) for v in text.split(","))
    return y0, y1, x0, x1


def foci_path(cfg, gene, r, dye, kind="foci"):
    d = os.path.join(cfg["output"], kind)
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, f"{gene}_round{r}_{dye}.csv")


def as_float(a):
    return np.asarray(a, dtype=np.float32)


def registered_rounds(cfg):
    """Panel rounds plus any round used only as a cell-segmentation channel."""
    rounds = set(cfg["panel"]) | set(cfg.get("registration", {}).get("extra_rounds", []))
    seg = cfg.get("segmentation", {})
    if seg.get("mode", "nuclei") == "cyto":
        rounds |= {int(c["round"]) for c in seg["cyto"]["channels"]}
    return sorted(rounds)
