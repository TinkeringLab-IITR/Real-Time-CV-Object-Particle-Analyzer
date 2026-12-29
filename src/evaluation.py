import numpy as np

from scipy.optimize import linear_sum_assignment


def evaluate_segmentation(gt, pred):

    gt_count = np.count_nonzero(np.unique(gt))
    pred_count = np.count_nonzero(np.unique(pred))

    gt_binary = gt > 0
    pred_binary = pred > 0

    intersection = np.logical_and(
        gt_binary,
        pred_binary
    ).sum()

    union = np.logical_or(
        gt_binary,
        pred_binary
    ).sum()

    total = gt_binary.sum() + pred_binary.sum()

    iou = intersection / union if union else 1.0

    dice = (
        2 * intersection / total
        if total else 1.0
    )

    count_error = (
        abs(pred_count - gt_count) / gt_count * 100
        if gt_count else np.nan
    )

    return {
        "gt_count": gt_count,
        "predicted_count": pred_count,
        "count_error_percent": count_error,
        "foreground_iou": iou,
        "dice": dice
    }


def evaluate_instances(gt, pred):

    gt_ids, gt_index = np.unique(
        gt, return_inverse=True
    )

    pred_ids, pred_index = np.unique(
        pred, return_inverse=True
    )

    n_gt = len(gt_ids)
    n_pred = len(pred_ids)

    intersection = np.bincount(
        gt_index.ravel() * n_pred + pred_index.ravel(),
        minlength=n_gt * n_pred
    ).reshape(n_gt, n_pred)

    gt_area = intersection.sum(
        axis=1, keepdims=True
    )

    pred_area = intersection.sum(
        axis=0, keepdims=True
    )

    union = gt_area + pred_area - intersection

    iou = intersection / np.maximum(union, 1)

    iou = iou[gt_ids != 0][:, pred_ids != 0]

    rows, cols = linear_sum_assignment(
        -(iou > 0.5).astype(float)
    )

    matched_iou = iou[rows, cols]

    matched_iou = matched_iou[
        matched_iou > 0.5
    ]

    tp = len(matched_iou)
    fp = iou.shape[1] - tp
    fn = iou.shape[0] - tp

    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "precision": tp / max(tp + fp, 1),
        "recall": tp / max(tp + fn, 1),
        "F1": 2 * tp / max(2 * tp + fp + fn, 1),
        "matched_mean_iou": (
            matched_iou.mean()
            if tp else 0
        )
    }
