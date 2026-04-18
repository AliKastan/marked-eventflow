"""Marked EventFlow entry point."""

import argparse
import os

from training.train import train
from evaluation.evaluate import evaluate


CKPT_DIR = "checkpoints"
BEST_TIME_CKPT = os.path.join(CKPT_DIR, "best_time_model.pt")
BEST_JOINT_CKPT = os.path.join(CKPT_DIR, "best_joint_model.pt")


def _eval_both(config_path: str) -> None:
    """Evaluate the two training checkpoints and print both result tables."""
    if os.path.exists(BEST_TIME_CKPT):
        evaluate(
            config_path,
            BEST_TIME_CKPT,
            results_path=os.path.join("evaluation", "results_best_time.json"),
            title="best_time_model (early-stop target)",
        )
    else:
        print(f"Skipping {BEST_TIME_CKPT} — not found.")

    if os.path.exists(BEST_JOINT_CKPT):
        evaluate(
            config_path,
            BEST_JOINT_CKPT,
            results_path=os.path.join("evaluation", "results_best_joint.json"),
            title="best_joint_model (post-warmup L_total)",
        )
    else:
        print(
            f"Skipping {BEST_JOINT_CKPT} — not found "
            "(training likely stopped before warmup completed)."
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Marked EventFlow")
    parser.add_argument(
        "--config", type=str, default="configs/stackoverflow.yaml"
    )
    parser.add_argument(
        "--mode", type=str, choices=["train", "eval", "both"], default="both"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Checkpoint to evaluate in --mode eval. If omitted, evaluates both "
             "best_time_model.pt and best_joint_model.pt.",
    )
    args = parser.parse_args()

    if args.mode == "train":
        train(args.config)
    elif args.mode == "eval":
        if args.checkpoint:
            evaluate(args.config, args.checkpoint)
        else:
            _eval_both(args.config)
    elif args.mode == "both":
        train(args.config)
        _eval_both(args.config)
