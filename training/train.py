"""Training loop for MarkedEventFlow."""

import os
import sys
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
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
    from .losses import LossTracker, get_lambda_schedule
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
    from marked_eventflow.training.losses import LossTracker, get_lambda_schedule


MODEL_REGISTRY = {
    "full": MarkedEventFlow,
    "no_hawkes": AblationNoHawkes,
    "no_mark": AblationNoMark,
    "independent": AblationIndependent,
}


def _pad_or_truncate(
    target_times: torch.Tensor,
    target_marks: torch.Tensor,
    n_events: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Make the (B, T) target tensors exactly (B, n_events) by right-padding
    with zeros or truncating."""
    T = target_times.size(1)
    if T == n_events:
        return target_times, target_marks
    if T > n_events:
        return target_times[:, :n_events], target_marks[:, :n_events]
    pad = n_events - T
    target_times = F.pad(target_times, (0, pad))
    target_marks = F.pad(target_marks, (0, pad))
    return target_times, target_marks


def _run_epoch(
    model: MarkedEventFlow,
    loader: DataLoader,
    device: torch.device,
    n_events: int,
    optimizer: torch.optim.Optimizer = None,
) -> Dict[str, float]:
    is_train = optimizer is not None
    model.train(is_train)
    tracker = LossTracker()

    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for batch in loader:
            h_times = batch["history_times"].to(device)
            h_marks = batch["history_marks"].to(device)
            h_mask = batch["history_mask"].to(device)
            t_times = batch["target_times"].to(device)
            t_marks = batch["target_marks"].to(device)
            t_times, t_marks = _pad_or_truncate(t_times, t_marks, n_events)

            losses = model(h_times, h_marks, t_times, t_marks, h_mask)
            if is_train:
                optimizer.zero_grad()
                losses["L_total"].backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
            tracker.update(losses)
    return tracker.summary()


def train(config_path: str, config_overrides: Dict = None):
    """Train a model.

    Returns the (best_time_ckpt_path, best_joint_ckpt_path_or_None) pair so
    that callers (ablation/multi-dataset drivers) can pick up the right
    checkpoints without guessing paths.
    """
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    if config_overrides:
        config.update(config_overrides)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    splits = load_splits(config["data_path"])
    K = splits["K"] or config["num_marks"]
    n_events = int(config.get("n_events", 10))
    batch_size = int(config.get("batch_size", 32))

    train_loader = DataLoader(
        splits["train"], batch_size=batch_size, shuffle=True, collate_fn=collate_fn
    )
    val_loader = DataLoader(
        splits["val"], batch_size=batch_size, shuffle=False, collate_fn=collate_fn
    )

    model_type = str(config.get("model_type", "full"))
    if model_type not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model_type={model_type!r}; expected one of {list(MODEL_REGISTRY)}"
        )
    ModelCls = MODEL_REGISTRY[model_type]
    print(f"model_type: {model_type} ({ModelCls.__name__})")

    model = ModelCls(
        n_marks=K,
        n_events=n_events,
        d_model=int(config.get("d_model", 256)),
        lambda_mark=0.0,  # set per-epoch via schedule below
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config.get("lr", 1e-3)),
        weight_decay=1e-4,
    )
    max_epochs = int(config.get("max_epochs", 100))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)

    warmup = int(config.get("warmup_epochs", 5))
    lambda_mark_final = float(config.get("lambda_mark", 1.0))
    patience = int(config.get("patience", 10))
    ckpt_dir = config.get("ckpt_dir", "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    # wandb: default to offline so it works without login; fall back to no-op.
    wandb_mode = config.get("wandb_mode", "offline")
    os.environ.setdefault("WANDB_SILENT", "true")
    wandb_enabled = False
    wandb = None
    try:
        import wandb as _wandb

        _wandb.init(project="marked-eventflow", config=config, mode=wandb_mode)
        wandb = _wandb
        wandb_enabled = True
    except Exception as e:  # pragma: no cover — environmental
        print(f"wandb disabled ({type(e).__name__}: {e})")

    # Two checkpoints with independent criteria:
    #   best_time  -> lowest val L_time (early-stopping target; L_time is stable
    #                 across epochs because it is not scaled by lambda)
    #   best_joint -> lowest val L_total, but only after the lambda warmup has
    #                 completed — otherwise we'd checkpoint an epoch where the
    #                 mark head is barely trained.
    best_time_val = float("inf")
    best_joint_val = float("inf")
    bad_epochs = 0

    for epoch in range(max_epochs):
        model.lambda_mark = get_lambda_schedule(epoch, warmup, lambda_mark_final)

        train_summary = _run_epoch(model, train_loader, device, n_events, optimizer)
        val_summary = _run_epoch(model, val_loader, device, n_events, optimizer=None)
        scheduler.step()

        train_loss = train_summary["L_total"]
        val_loss = val_summary["L_total"]
        val_time = val_summary["L_time"]

        if wandb_enabled:
            try:
                wandb.log(
                    {
                        "epoch": epoch,
                        "train/L_time": train_summary["L_time"],
                        "train/L_mark": train_summary["L_mark"],
                        "train/L_total": train_summary["L_total"],
                        "val/L_time": val_summary["L_time"],
                        "val/L_mark": val_summary["L_mark"],
                        "val/L_total": val_summary["L_total"],
                        "lambda_mark": model.lambda_mark,
                        "lr": optimizer.param_groups[0]["lr"],
                    }
                )
            except Exception as e:  # pragma: no cover
                print(f"wandb.log failed ({e}); continuing without logging.")

        print(
            f"Epoch {epoch}/{max_epochs}: "
            f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
            f"val_L_time={val_time:.4f} | L_time={train_summary['L_time']:.4f} "
            f"L_mark={train_summary['L_mark']:.4f} lambda={model.lambda_mark:.3f}"
        )

        improved_time = val_time < best_time_val
        if improved_time:
            best_time_val = val_time
            bad_epochs = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "val_loss": val_loss,
                    "val_L_time": val_time,
                    "lambda_mark": model.lambda_mark,
                },
                os.path.join(ckpt_dir, "best_time_model.pt"),
            )
        else:
            bad_epochs += 1

        if epoch >= warmup and val_loss < best_joint_val:
            best_joint_val = val_loss
            torch.save(
                {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "val_loss": val_loss,
                    "val_L_time": val_time,
                    "lambda_mark": model.lambda_mark,
                },
                os.path.join(ckpt_dir, "best_joint_model.pt"),
            )

        if bad_epochs >= patience:
            print(
                f"Early stopping at epoch {epoch} "
                f"(no val L_time improvement for {patience} epochs)"
            )
            break

    if wandb_enabled:
        try:
            wandb.finish()
        except Exception:  # pragma: no cover
            pass

    best_time_path = os.path.join(ckpt_dir, "best_time_model.pt")
    best_joint_path = os.path.join(ckpt_dir, "best_joint_model.pt")
    return {
        "model": model,
        "best_time_ckpt": best_time_path if os.path.exists(best_time_path) else None,
        "best_joint_ckpt": best_joint_path if os.path.exists(best_joint_path) else None,
        "best_time_val": best_time_val,
        "best_joint_val": best_joint_val if best_joint_val != float("inf") else None,
    }


if __name__ == "__main__":
    train("configs/stackoverflow.yaml")
