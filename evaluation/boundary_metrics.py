"""Streaming class boundaries, square erosion bands and Euclidean BF1 matches.

No SciPy/OpenCV dependency. Ignore-adjacent pixels are conservatively excluded;
see README for the difference from instance Boundary IoU.
"""
import math
import numpy as np
from .segmentation_metrics import labels, divide


def shift(mask, dy, dx, fill=False):
    h, w = mask.shape
    result = np.full_like(mask, fill)
    if abs(dy) < h and abs(dx) < w:
        result[max(0, dy):min(h, h+dy), max(0, dx):min(w, w+dx)] = mask[
            max(0, -dy):min(h, h-dy), max(0, -dx):min(w, w-dx)]
    return result


def erode(mask, radius):
    out = mask.copy()
    for _ in range(radius):
        out = np.logical_and.reduce([shift(out, y, x) for y in (-1, 0, 1)
                                     for x in (-1, 0, 1)])
    return out


def safe_pixels(valid, radius):
    # Image edge is real, unlike an internal void edge.
    out = valid.copy()
    for _ in range(radius):
        out = np.logical_and.reduce([shift(out, y, x, fill=True)
                                     for y in (-1, 0, 1) for x in (-1, 0, 1)])
    return out


def dilate_disk(mask, radius):
    out = np.zeros_like(mask)
    for y in range(-math.ceil(radius), math.ceil(radius)+1):
        for x in range(-math.ceil(radius), math.ceil(radius)+1):
            if x*x + y*y <= radius*radius:
                out |= shift(mask, y, x)
    return out


class BoundaryMetrics:
    def __init__(self, width_px=None, width_ratio=0.02, tolerance_px=2, ignore_index=255,
                 *, num_classes=19, evaluated_class_indices=None):
        if width_px is not None and (isinstance(width_px, bool) or
                                     not isinstance(width_px, int) or width_px < 1):
            raise ValueError('width_px must be a positive integer')
        if not math.isfinite(width_ratio) or width_ratio <= 0:
            raise ValueError('width_ratio must be finite and positive')
        if not math.isfinite(tolerance_px) or tolerance_px < 0:
            raise ValueError('tolerance_px must be finite and nonnegative')
        self.width_px, self.width_ratio = width_px, width_ratio
        self.tolerance = tolerance_px
        self.ignore_index = ignore_index
        self.num_classes = num_classes
        self.evaluated_class_indices = (
            tuple(evaluated_class_indices) if evaluated_class_indices is not None
            else tuple(range(num_classes))
        )
        # intersection, union, matched prediction, prediction, matched GT, GT
        self.counts = np.zeros((6, len(self.evaluated_class_indices)), dtype=np.int64)
        self.widths = set()

    def update(self, prediction, target):
        prediction, target = labels(prediction), labels(target)
        if prediction.shape != target.shape:
            raise ValueError('Prediction and GT shapes differ')
        h, w = target.shape[-2:]
        width = self.width_px or max(1, int(round(self.width_ratio * math.hypot(h, w))))
        self.widths.add(width)
        for pred, gt in zip(prediction, target):
            valid = (gt >= 0) & (gt < self.num_classes) & (gt != self.ignore_index)
            band_safe = safe_pixels(valid, width)
            line_safe = safe_pixels(valid, 1 + math.ceil(self.tolerance))
            for index, c in enumerate(self.evaluated_class_indices):
                g, p = (gt == c) & valid, (pred == c) & valid
                if not (g.any() or p.any()):
                    continue
                gb = (g & ~erode(g, width)) & band_safe
                pb = (p & ~erode(p, width)) & band_safe
                gl = (g & ~erode(g, 1)) & line_safe
                pl = (p & ~erode(p, 1)) & line_safe
                self.counts[:, index] += (
                    (gb & pb).sum(), (gb | pb).sum(),
                    (pl & dilate_disk(gl, self.tolerance)).sum(), pl.sum(),
                    (gl & dilate_disk(pl, self.tolerance)).sum(), gl.sum())

    def compute(self):
        intersection, union, pmatch, pcount, gmatch, gcount = self.counts
        iou = divide(intersection, union, empty=1.0)
        # Both empty = perfect; one empty = all scores zero.
        both_empty = (pcount == 0) & (gcount == 0)
        precision = np.where(both_empty, 1.0, divide(pmatch, pcount))
        recall = np.where(both_empty, 1.0, divide(gmatch, gcount))
        f1 = divide(2 * precision * recall, precision + recall)
        widths = sorted(self.widths)
        return dict(boundary_miou=float(iou.mean()), boundary_iou_per_class=iou.tolist(),
                    boundary_width_px=widths[0] if len(widths) == 1 else widths,
                    boundary_width_ratio=self.width_ratio if self.width_px is None else None,
                    boundary_f1=float(f1.mean()), boundary_precision=float(precision.mean()),
                    boundary_recall=float(recall.mean()), boundary_f1_per_class=f1.tolist(),
                    boundary_precision_per_class=precision.tolist(),
                    boundary_recall_per_class=recall.tolist(),
                    boundary_tolerance_px=self.tolerance, boundary_counts=self.counts.tolist(),
                    boundary_empty_policy=(
                        'both empty=1; one empty=0; fixed mean of '
                        f'{len(self.evaluated_class_indices)} classes'
                    ),
                    boundary_ignore_policy='exclude Chebyshev void halo: width for IoU; 1+ceil(tolerance) for F1')
