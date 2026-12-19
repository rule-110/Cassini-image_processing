# cassini-seg

Image-analysis pipeline for **Cassini** multi-round rolling-circle-amplification (RCA) imaging
of tissue sections. It takes one stitched multichannel TIFF per imaging round and produces:

- the position of every RNA focus for every gene (FIJI *Find Maxima*-style detection),
- an affine registration of every round onto a reference round,
- Cellpose cell segmentation from a **cell membrane / cell-body marker** plus DAPI, or from DAPI
  alone (nuclei expanded) when no marker was imaged,
- a per-focus nucleus/cell assignment and a **cell × gene count matrix**.

> **Original paper scripts.** The FIJI/Python workflow used for the Cassini paper is
> still in this repository, unchanged: `convert_ims_to_tif.ijm`,
> `crop_fiji_macro_from_tif.ijm`, `align_tifs.py` and `count_foci.ijm`. See
> `README.txt`, and the `V1.0` tag for the published version. The `cassini_seg`
> package below is a newer, end-to-end Python pipeline.

```
round TIFFs (C,Y,X) ──► register (DAPI, affine) ──┐
          │                                       ├─► assign ─► cell_by_gene_counts.csv
          └──────────► detect (per gene) ─────────┤
DAPI + cell marker ──► segment (Cellpose) ────────┘
```

## Installation

```bash
git clone <this repository>
cd cassini-segmentation
python -m venv .venv && source .venv/bin/activate
pip install -e ".[test]"
pytest -q
```

Cellpose 3 is installed with PyTorch. For a GPU, install the CUDA build of PyTorch first
(see pytorch.org), then run `pip install -e .`. A GPU is optional, but Cellpose is
much faster with one.

## Quick start with synthetic data

No real sample has a membrane marker yet, so the package includes a synthetic dataset
with a known answer. It has two RNA rounds (4 genes) and one membrane-marker round, each
imaged with a different rotation and shift. It shows the whole workflow and checks it:

```bash
cassini-seg make-demo --out demo                 # ~10 s, writes demo/images, demo/truth, demo/demo.yaml
cassini-seg run --config demo/demo.yaml          # ~1 min on a GPU
cassini-seg evaluate-demo --out demo             # scores the run against the ground truth
```

Results on the synthetic data (1,270 cells):

| | Membrane marker (`cyto`) | DAPI only (`nuclei`, +3 µm) |
|---|---|---|
| Cells found (recall / precision) | 99.8% / 100% | 100% / 100% |
| Mean IoU with true cells | 0.84 | 0.79 |
| Registration error (max) | 0.4 px | 0.4 px |
| Foci detected (recall / precision) | 93% / 100% | 93% / 100% |
| **Foci assigned to the correct cell** | **96%** | 82% |
| Cell type from counts | 99.9% | 99.8% |

`tests/test_synthetic_pipeline.py` runs the same check.

## Usage

Two templates are provided:

- **`configs/example_membrane_marker.yaml`** is for a sample with a cell marker. The marker
  is an extra acquisition registered on DAPI, so it can be imaged in any round, before or
  after the RNA rounds, or in its own file (`images.files`).
- **`configs/example_sample75.yaml`** is for the Cassini sample 75 data, which has no marker
  (DAPI-only mode).

1. Copy a template and edit it:
   - `images.pattern`: path to the round TIFFs, using `{round}` as the round number.
   - `channels`: which TIFF channel holds which dye.
   - `panel`: which gene each round and dye images.
   - `output`: where results are written.
2. Run all steps:

```bash
cassini-seg run --config configs/my_sample.yaml
```

or one step at a time (`register`, `detect`, `segment`, `assign`):

```bash
cassini-seg register --config my.yaml
cassini-seg detect   --config my.yaml      # resumable: finished genes are skipped
cassini-seg segment  --config my.yaml
cassini-seg assign   --config my.yaml
```

To test on a small region first, use `--roi y0,y1,x0,x1` (reference-round pixels).
Registration always runs on the full image.

```bash
cassini-seg run --config my.yaml --roi 4000,7000,9000,12000
```

Timing for a 15 k × 20 k px section on a laptop (16 cores, RTX 4060):

| Step | Time |
|---|---|
| Registration | ~1 min |
| Detection | ~5 min per gene |
| Segmentation | ~6 min (nuclei) + ~6 min (cells) |
| Assignment | a few minutes |

## Outputs (`output/`)

| File | Content |
|---|---|
| `registration.json` | 3×3 affine matrix for each round (round px → reference px), with the patch count and residual error |
| `foci/<gene>_round<r>_<dye>.csv` | every local maximum: `x_px, y_px` (in that round's image), `intensity`, `prominence_min` |
| `detection_summary.csv` | number of foci per gene at each prominence level |
| `segmentation/nuclei_labels.tif`, `cell_labels.tif` | label images in the reference frame |
| `segmentation/cells.csv` | for each cell: centroid, cell area, linked `nucleus_id` and nucleus area (px and µm) |
| `segmentation/qc/metrics.json` | number of cells and nuclei, % of nuclei inside a cell, % of cells with a nucleus, cell-area quantiles, nucleus/cell area ratio, tissue coverage |
| `segmentation/qc/preview_*.png` | overlays of the densest windows: marker in grey, DAPI in blue, cells in red, nuclei in cyan |
| `assigned/<gene>_round<r>_<dye>.csv` | foci with `x_ref_px, y_ref_px, x_um, y_um, nucleus_id, cell_id` (0 = unassigned) |
| `cell_by_gene_counts.csv` | foci per cell per gene, at the thresholds set in the config |
| `assignment_stats.csv` | per gene: foci above threshold, fraction in nuclei and in cells, and the chance level |

## Method

**Registration.** First, a translation is found by phase correlation on DAPI downsampled
8×. Then the local shift of 512 px DAPI patches on a 1000 px grid is measured by
phase correlation, with sub-pixel precision. An affine transform is fitted to these shifts
with RANSAC, which rejects bad patches. Background patches, whose standard deviation is
below `min_std`, are ignored.

> **Register on DAPI, not on the 488 channel.** On the Cassini data, rounds are
> offset from each other by up to ~90 px, and the offset varies across the section,
> so a single translation is not enough. Phase correlation on the 488 channel
> (ATTO488 plus autofluorescence) returned misleadingly small shifts. The DAPI-based
> transform is the one that matches the foci. `assignment_stats.csv` lets you check
> this for every gene: correctly registered genes are enriched in cells well above
> `chance_frac_in_cell`.

**Foci detection.** This reimplements FIJI *Find Maxima* with a *prominence* threshold.
Regional maxima are found with `h_maxima` at a low base prominence; plateaus are
reduced to their centroid. Each maximum then gets the highest prominence from a
ladder (default 90…500) at which it is still detected, stored as `prominence_min`.
You can then apply any threshold afterwards without re-running detection:
`df[df.prominence_min >= 200]`. The image is processed in overlapping tiles, keeping
only the maxima in each tile's core, so no focus is counted twice.

Default thresholds were calibrated against manual FIJI Find Maxima on the same images:
- Cy5: 200 (300 for Slc17a7).
- Cy3: 125.
- ATTO488: 125. Not calibrated against manual counts, and this channel also carries
  tissue autofluorescence, so check it visually.

**Segmentation.** Cellpose 3 runs on large overlapping tiles (2048 px, 128 px overlap).
Each object is kept only by the tile whose core contains its centroid, which avoids
duplicates at tile edges. Tiles without DAPI signal are skipped. Nuclei are always
segmented on DAPI from the reference round (`cyto3`, diameter 24 px ≈ 7 µm). Cells are
then defined by `segmentation.mode`:

- **`cyto`**: Cellpose `cyto3`, or any model given by name or path, with a **cell-body/membrane channel** as the
  cytoplasm input and DAPI as the nuclear input (diameter 36 px ≈ 11 µm).
  - The cell channel is built from one or more sources listed under
    `segmentation.cyto.channels`. Each source is any round and channel, can be smoothed
    (`sigma`), inverted (`invert`) and weighted (`weight`), and sources are combined by
    pixel-wise maximum.
  - Rounds that are not in the gene panel (e.g. an antibody round) are registered
    automatically and warped into the reference frame.
  - With `require_nucleus: true`, cells that contain no DAPI nucleus are discarded,
    which removes false cells in vessels and tissue gaps.
  - Each cell is linked to the nucleus it overlaps most (`nucleus_id` in `cells.csv`).
- **`nuclei`** (when no marker exists): nuclei are expanded by `nuclei.expand_um` (default 3 µm) with
  `skimage.segmentation.expand_labels`. Use this when no cell-body marker is available.

**Using a new cell marker.**

1. Image the marker together with DAPI. DAPI is what registers it onto the RNA rounds.
2. Add the acquisition as a round, either with the `images.pattern` or as an explicit file
   in `images.files`. Name its channel in `channels`, and list it under
   `segmentation.cyto.channels`.
3. Run `cassini-seg segment` on a region (`--roi`), and look at
   `segmentation/qc/preview_*.png` and `metrics.json`:
   - Nearly all nuclei should be inside a cell (`frac_nuclei_inside_a_cell` close to 1).
   - The nucleus/cell area ratio should be plausible for the tissue (about 0.2–0.5 in brain).
   - Cell outlines should follow the marker.
4. Tune the settings if needed:
   - `diameter_px` is the most important setting.
   - Lower `cellprob_threshold` (e.g. −1 to −3) for dim markers.
   - Raise `flow_threshold` to keep irregular cells.
   - Smooth a speckled marker with `sigma`.
5. If the built-in `cyto3` model still fails, which can happen with an unusual marker, train
   a Cellpose model on a few hand-corrected tiles (Cellpose GUI, *human-in-the-loop*).
   Then put the path of the trained model in `cyto.model`.

Several sources can be combined, for example a membrane stain plus a cytoplasmic stain. A
source can be inverted, for signals where cell bodies are dark. Without any marker,
surrogate signals can be used; `example_sample75.yaml` shows NeuN plus inverted 488
autofluorescence as a commented-out example. On a test region of sample 75 this surrogate
gave tighter cells: about 15% of the tissue covered, against 24% for nucleus + 3 µm. Foci
inside cells were more enriched over chance (median 2.9× vs 2.3×), but fewer foci were
captured overall (43% vs 56%).

Whatever the mode, transcripts located in processes, such as myelin (Mbp, Cldn11),
astrocyte processes (Gfap, Slc1a2) or dendrites (Ddn), are under-assigned to cells.

**Assignment.** Each focus is mapped to the reference frame with its round's affine
transform. It gets the nucleus and cell label at that pixel.

## Input format

- One TIFF per round, with axes (C, Y, X). The channel order is set in the config.
- All rounds are of the same section, roughly pre-aligned, so that offsets are well below
  128 px after the coarse step.
- Uncompressed TIFFs are memory-mapped. Compressed ones are loaded into memory: one
  15 k × 20 k × 4 uint16 round is about 2.5 GB.
