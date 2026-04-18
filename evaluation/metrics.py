"""Evaluation metrics for marked temporal point processes."""

from typing import Dict, List, Tuple

import numpy as np
import ot
from scipy.optimize import linear_sum_assignment


def compute_otd(
    pred_times: List[np.ndarray],
    true_times: List[np.ndarray],
) -> float:
    """Wasserstein-1 distance on event times, averaged across sequences."""
    otds = []
    for p, t in zip(pred_times, true_times):
        n, m = len(p), len(t)
        if n == 0 or m == 0:
            continue
        a = np.ones(n, dtype=np.float64) / n
        b = np.ones(m, dtype=np.float64) / m
        M = np.abs(p.astype(np.float64)[:, None] - t.astype(np.float64)[None, :])
        otds.append(float(ot.emd2(a, b, M)))
    return float(np.mean(otds)) if otds else 0.0


def compute_rmse(
    pred_times: List[np.ndarray],
    true_times: List[np.ndarray],
) -> float:
    """Per-sequence Hungarian-matched RMSE on times, averaged."""
    rmses = []
    for p, t in zip(pred_times, true_times):
        if len(p) == 0 or len(t) == 0:
            continue
        cost = np.abs(p.astype(np.float64)[:, None] - t.astype(np.float64)[None, :])
        row_ind, col_ind = linear_sum_assignment(cost)
        diffs = p[row_ind].astype(np.float64) - t[col_ind].astype(np.float64)
        rmses.append(float(np.sqrt(np.mean(diffs ** 2))))
    return float(np.mean(rmses)) if rmses else 0.0


def compute_mark_accuracy(
    pred_times: List[np.ndarray],
    pred_marks: List[np.ndarray],
    true_times: List[np.ndarray],
    true_marks: List[np.ndarray],
) -> Tuple[float, Dict[int, float]]:
    """Hungarian-match times then compare marks; overall + per-class accuracy."""
    correct = 0
    total = 0
    per_class_correct: Dict[int, int] = {}
    per_class_total: Dict[int, int] = {}

    for pt, pm, tt, tm in zip(pred_times, pred_marks, true_times, true_marks):
        if len(pt) == 0 or len(tt) == 0:
            continue
        cost = np.abs(pt.astype(np.float64)[:, None] - tt.astype(np.float64)[None, :])
        row_ind, col_ind = linear_sum_assignment(cost)
        for ri, ci in zip(row_ind, col_ind):
            p_cls = int(pm[ri])
            t_cls = int(tm[ci])
            total += 1
            per_class_total[t_cls] = per_class_total.get(t_cls, 0) + 1
            if p_cls == t_cls:
                correct += 1
                per_class_correct[t_cls] = per_class_correct.get(t_cls, 0) + 1

    overall = correct / total if total > 0 else 0.0
    per_class = {
        cls: per_class_correct.get(cls, 0) / n
        for cls, n in per_class_total.items()
    }
    return overall, per_class


def compute_joint_otd(
    pred_times: List[np.ndarray],
    pred_marks: List[np.ndarray],
    true_times: List[np.ndarray],
    true_marks: List[np.ndarray],
    alpha: float = 1.0,
) -> float:
    """Wasserstein-1 with joint (time, mark) cost c = |dt| + alpha*1[m1!=m2]."""
    otds = []
    for pt, pm, tt, tm in zip(pred_times, pred_marks, true_times, true_marks):
        n, m = len(pt), len(tt)
        if n == 0 or m == 0:
            continue
        a = np.ones(n, dtype=np.float64) / n
        b = np.ones(m, dtype=np.float64) / m
        time_cost = np.abs(
            pt.astype(np.float64)[:, None] - tt.astype(np.float64)[None, :]
        )
        mark_diff = (pm[:, None] != tm[None, :]).astype(np.float64)
        M = time_cost + alpha * mark_diff
        otds.append(float(ot.emd2(a, b, M)))
    return float(np.mean(otds)) if otds else 0.0
