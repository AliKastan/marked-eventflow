"""Evaluate a trained MarkedEventFlow checkpoint on the test split."""

import json
import os
import sys
from typing import Dict, List

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

try:
    from ..data.dataset import collate_fn, load_splits
    from ..model.ablations import (
        AblationIndependent,
        AblationNoHawkes,
        AblationNoMark,
    )
    from ..model.marked_eventflow import MarkedEventFlow
    from .metrics import (
        compute_joint_otd,
        compute_mark_accuracy,
        compute_otd,
        compute_rmse,
    )
except ImportError:
    sys.path.insert(
        0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    )
    from marked_eventflow.data.dataset import collate_fn, load_splits
    from marked_eventflow.model.ablations import (
        AblationIndependent,
        AblationNoHawkes,
        AblationNoMark,
    )
    from marked_eventflow.model.marked_eventflow import MarkedEventFlow
    from marked_eventflow.evaluation.metrics import (
        compute_joint_otd,
        compute_mark_accuracy,
        compute_otd,
        compute_rmse,
    )


_EVAL_MODEL_REGISTRY = {
    "full": MarkedEventFlow,
    "no_hawkes": AblationNoHawkes,
    "no_mark": AblationNoMark,
    "independent": AblationIndependent,
}


RESULTS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.json")


def _print_results(
    otd: float, rmse: float, mark_acc: float, joint: float, title: str = ""
) -> None:
    header = "MARKED EVENTFLOW - EVALUATION RESULTS"
    if title:
        header = f"{header} [{title}]"
    print("=" * max(48, len(header)))
    print(header)
    print("=" * max(48, len(header)))
    print(f"OTD (time only):      {otd:.4f}")
    print(f"RMSE:                 {rmse:.4f}")
    print(f"Mark Accuracy:        {mark_acc:.4f}")
    print(f"Joint OTD:            {joint:.4f}")
    print("=" * max(48, len(header)))
    print("EventFlow (unmarked) OTD from paper: ~0.2 (reference)")
    print("=" * max(48, len(header)))


def _save_results(results: Dict, path: str = RESULTS_PATH) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved results to {path}")


def evaluate(
    config_path: str,
    checkpoint_path: str,
    results_path: str = RESULTS_PATH,
    title: str = "",
) -> Dict:
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    splits = load_splits(config["data_path"])
    K = splits["K"] or config["num_marks"]
    n_events = int(config.get("n_events", 10))

    test_loader = DataLoader(
        splits["test"],
        batch_size=int(config.get("batch_size", 32)),
        shuffle=False,
        collate_fn=collate_fn,
    )

    model_type = str(config.get("model_type", "full"))
    if model_type not in _EVAL_MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model_type={model_type!r}; expected one of "
            f"{list(_EVAL_MODEL_REGISTRY)}"
        )
    ModelCls = _EVAL_MODEL_REGISTRY[model_type]
    model = ModelCls(
        n_marks=K,
        n_events=n_events,
        d_model=int(config.get("d_model", 256)),
    ).to(device)
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(
        f"Loaded checkpoint from {checkpoint_path} "
        f"(model_type={model_type}, val_loss={ckpt.get('val_loss')})"
    )

    pred_t: List[np.ndarray] = []
    pred_m: List[np.ndarray] = []
    true_t: List[np.ndarray] = []
    true_m: List[np.ndarray] = []

    with torch.no_grad():
        for batch in test_loader:
            h_times = batch["history_times"].to(device)
            h_marks = batch["history_marks"].to(device)
            h_mask = batch["history_mask"].to(device)

            p_times, p_marks = model.sample(h_times, h_marks, h_mask, n_steps=100)
            p_times = p_times.cpu().numpy()
            p_marks = p_marks.cpu().numpy()

            t_times = batch["target_times"].numpy()
            t_marks = batch["target_marks"].numpy()
            t_mask = batch["target_mask"].numpy()

            B = p_times.shape[0]
            for i in range(B):
                valid = t_mask[i].astype(bool)
                true_t.append(t_times[i][valid])
                true_m.append(t_marks[i][valid])
                pred_t.append(p_times[i])
                pred_m.append(p_marks[i])

    otd = compute_otd(pred_t, true_t)
    rmse = compute_rmse(pred_t, true_t)
    mark_acc, per_class = compute_mark_accuracy(pred_t, pred_m, true_t, true_m)
    joint = compute_joint_otd(pred_t, pred_m, true_t, true_m)

    _print_results(otd, rmse, mark_acc, joint, title=title)
    results = {
        "otd": otd,
        "rmse": rmse,
        "mark_accuracy": mark_acc,
        "per_class_accuracy": {str(k): v for k, v in per_class.items()},
        "joint_otd": joint,
        "n_sequences": len(pred_t),
        "checkpoint": checkpoint_path,
    }
    _save_results(results, path=results_path)
    return results


def evaluate_mock() -> Dict:
    """Sanity-check metrics on random pred/ground-truth arrays, no model needed."""
    rng = np.random.default_rng(0)
    n_seqs = 20
    K = 22

    pred_t, pred_m, true_t, true_m = [], [], [], []
    for _ in range(n_seqs):
        n_p = int(rng.integers(5, 15))
        n_g = int(rng.integers(5, 15))
        pred_t.append(np.sort(rng.random(n_p)).astype(np.float32))
        true_t.append(np.sort(rng.random(n_g)).astype(np.float32))
        pred_m.append(rng.integers(0, K, size=n_p).astype(np.int64))
        true_m.append(rng.integers(0, K, size=n_g).astype(np.int64))

    otd = compute_otd(pred_t, true_t)
    rmse = compute_rmse(pred_t, true_t)
    mark_acc, per_class = compute_mark_accuracy(pred_t, pred_m, true_t, true_m)
    joint = compute_joint_otd(pred_t, pred_m, true_t, true_m)

    _print_results(otd, rmse, mark_acc, joint)

    for name, v in [("otd", otd), ("rmse", rmse), ("mark_acc", mark_acc), ("joint", joint)]:
        assert np.isfinite(v), f"metric {name} is not finite: {v}"

    results = {
        "otd": otd,
        "rmse": rmse,
        "mark_accuracy": mark_acc,
        "per_class_accuracy": {str(k): v for k, v in per_class.items()},
        "joint_otd": joint,
        "n_sequences": n_seqs,
        "mock": True,
    }
    _save_results(results)
    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--mock", action="store_true", help="run mock metric check")
    parser.add_argument("--config", default="configs/stackoverflow.yaml")
    parser.add_argument("--checkpoint", default="checkpoints/best_model.pt")
    args = parser.parse_args()

    if args.mock:
        evaluate_mock()
    else:
        evaluate(args.config, args.checkpoint)
