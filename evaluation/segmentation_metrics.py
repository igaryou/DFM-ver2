"""Dataset-level 19-class region metrics; invalid predictions count as FN."""
import numpy as np

CLASSES = ('road', 'sidewalk', 'building', 'wall', 'fence', 'pole',
           'traffic_light', 'traffic_sign', 'vegetation', 'terrain', 'sky',
           'person', 'rider', 'car', 'truck', 'bus', 'train', 'motorcycle', 'bicycle')


def labels(value):
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    value = np.asarray(value)
    if value.ndim == 2:
        value = value[None]
    if value.ndim != 3 or not np.issubdtype(value.dtype, np.integer):
        raise ValueError('Expected integer labels [H,W] or [B,H,W]')
    return value.astype(np.int64, copy=False)


def divide(a, b, empty=0.0):
    a, b = np.broadcast_arrays(np.asarray(a, dtype=float), np.asarray(b, dtype=float))
    return np.divide(a, b, out=np.full(a.shape, empty, dtype=float), where=b != 0)


class SegmentationMetrics:
    def __init__(self, ignore_index=255):
        self.ignore_index = ignore_index
        # Last column retains every non-class prediction, including void.
        self.confusion = np.zeros((19, 20), dtype=np.int64)
        self.images = 0

    def update(self, prediction, target):
        prediction, target = labels(prediction), labels(target)
        if prediction.shape != target.shape:
            raise ValueError('Prediction and GT shapes differ')
        valid = (target >= 0) & (target < 19) & (target != self.ignore_index)
        pred = np.where((prediction >= 0) & (prediction < 19), prediction, 19)
        self.confusion += np.bincount(
            20 * target[valid] + pred[valid], minlength=380).reshape(19, 20)
        self.images += len(target)

    def compute(self):
        tp = np.diag(self.confusion[:, :19])
        gt = self.confusion.sum(1)
        predicted = self.confusion[:, :19].sum(0)
        union = gt + predicted - tp
        iou = divide(tp, union)
        present = union > 0
        # Compatibility reference for discrimination: invalid predictions filtered.
        legacy = self.confusion[:, :19]
        legacy_union = legacy.sum(1) + legacy.sum(0) - tp
        legacy_iou = divide(tp, legacy_union)
        return dict(
            mIoU=float(iou.mean()), pixel_accuracy=float(divide(tp.sum(), gt.sum())),
            iou_per_class=iou.tolist(), confusion_matrix=self.confusion.tolist(),
            tp_per_class=tp.tolist(), fp_per_class=(predicted-tp).tolist(),
            fn_per_class=(gt-tp).tolist(), image_count=self.images,
            valid_gt_pixels=int(gt.sum()), empty_class_policy='zero; fixed mean of 19 classes',
            miou_present_classes=float(iou[present].mean()) if present.any() else 0.0,
            legacy_discrimination_miou=float(legacy_iou[legacy_union > 0].mean())
            if (legacy_union > 0).any() else 0.0,
            legacy_discrimination_pixel_accuracy=float(divide(tp.sum(), legacy.sum())),
        )
