import numpy as np
from scipy import ndimage as ndi

from cassini_seg.assignment import lookup
from cassini_seg.detection import detect
from cassini_seg.registration import fit_affine, patch_matches


def _texture(shape, seed=0):
    rng = np.random.default_rng(seed)
    return (ndi.gaussian_filter(rng.random(shape), 4) * 4000).astype(np.float32)


def test_registration_recovers_shift():
    ref = _texture((3000, 3000))
    dy, dx = 37, -22
    mov = np.roll(ref, (-dy, -dx), axis=(0, 1))  # feature at p in mov sits at p + (dy, dx) in ref
    src, dst = patch_matches(ref, mov, patch=256, step=400, min_std=1, coarse_downsample=4)
    model, stats = fit_affine(src, dst)
    shift = model([[1500, 1500]])[0] - (1500, 1500)
    assert np.allclose(shift, (dx, dy), atol=0.5), shift
    assert stats["median_residual_px"] < 0.5


def test_detection_finds_spots_and_ranks_prominence():
    img = np.full((600, 600), 100, np.uint16)
    spots = {(100, 100): 1000, (300, 400): 150}  # (y, x): height above background
    for (y, x), h in spots.items():
        img[y, x] += h
    img = ndi.gaussian_filter(img.astype(float), 0.5).astype(np.uint16)
    D = detect(img, base=20, ladder=(50, 200), tile=256, overlap=16, workers=2)
    found = {(int(y), int(x)): int(p) for x, y, _, p in D}
    assert found[(100, 100)] == 200
    assert found[(300, 400)] == 50
    assert len(found) == 2


def test_lookup_handles_out_of_bounds():
    lab = np.zeros((10, 10), np.uint32)
    lab[2:5, 2:5] = 7
    out = lookup(lab, np.array([3.2, -1, 50, 8]), np.array([3.4, 2, 2, 8]))
    assert out.tolist() == [7, 0, 0, 0]


def test_cell_channel_warps_into_reference_frame():
    from skimage.transform import AffineTransform

    from cassini_seg.segmentation import CellChannel

    ref = _texture((800, 800), seed=3)
    dy, dx = 13, -7
    mov = np.roll(ref, (-dy, -dx), axis=(0, 1))  # round image; feature at p sits at p + (dx, dy) in ref
    t = AffineTransform(translation=(dx, dy))
    warped = CellChannel(mov, t, sigma=0)._read(100, 400, 200, 500)
    assert np.allclose(warped, ref[100:400, 200:500], atol=1e-3)
