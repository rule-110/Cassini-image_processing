"""Map foci to the reference frame and assign them to nuclei and cells."""
import numpy as np


def to_reference(transform, x, y):
    xy = transform(np.c_[x, y])
    return xy[:, 0], xy[:, 1]


def lookup(label_img, x, y):
    """Label under each (x, y); 0 outside the image or outside any object."""
    H, W = label_img.shape
    xi, yi = np.rint(x).astype(int), np.rint(y).astype(int)
    ok = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
    out = np.zeros(len(xi), label_img.dtype)
    out[ok] = label_img[yi[ok], xi[ok]]
    return out


def bbox_in_round(transform, roi, H, W, margin=200):
    """Bounding box (y0, y1, x0, x1) in round coordinates covering a reference-frame ROI."""
    y0, y1, x0, x1 = roi
    corners = np.array([[x0, y0], [x1, y0], [x0, y1], [x1, y1]], float)
    c = transform.inverse(corners)
    return (max(0, int(c[:, 1].min()) - margin), min(H, int(c[:, 1].max()) + margin),
            max(0, int(c[:, 0].min()) - margin), min(W, int(c[:, 0].max()) + margin))
