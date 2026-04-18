"""Train + evaluate all model variants on StackOverflow and print a table."""

import json
import math
import os
import sys
import traceback
from typing import Dict, List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
if os.path.dirname(ROOT) not in sys.path:
    sys.path.insert(0, os.path.dirname(ROOT))

from marked_eventflow.evaluation.evaluate import evaluate
from marked_eventflow.training.train import train


VARIANTS = [
    # display_name, config_path, ckpt_dir, pretty_row_name, reports_marks
    (
        "full",
        os.path.join(ROOT, "configs", "stackoverflow.yaml"),
        "checkpoints/full",
        "Full Model (ours)",
        True,
    ),
    (
        "no_hawkes",
        os.path.join(ROOT, "configs", "ablation_no_hawkes.yaml"),
        "checkpoints/no_hawkes",
        "No Hawkes (joint flow)",
        True,
    ),
    (
        "independent",
        os.path.join(ROOT, "configs", "ablation_independent.yaml"),
        "checkpoints/independent",
        "Independent heads",
        True,
    ),
    (
        "no_mark",
        os.path.join(ROOT, "configs", "ablation_no_mark.yaml"),
        "checkpoints/no_mark",
        "No Mark (time only)",
        False,
    ),
]


COMMON_OVERRIDES = {
    "lr": 3.0e-4,
    "max_epochs": 10,
    "warmup_epochs": 10,
    "batch_size": 64,
}


def _try_train(config_path: str, ckpt_dir: str) -> Dict:
    """Train once; if the result is non-finite or raises, halve LR and retry once."""
    overrides = dict(COMMON_OVERRIDES)
    overrides["ckpt_dir"] = ckpt_dir
    try:
        result = train(config_path, config_overrides=overrides)
        val = result.get("best_time_val", float("inf"))
        if val is None or not math.isfinite(val):
            raise RuntimeError(f"best_time_val is non-finite ({val!r})")
        return result
    except Exception as e:
        print(f"[ablation] initial train failed ({type(e).__name__}: {e}); "
              "retrying with lr / 2")
        traceback.print_exc()
        overrides["lr"] = overrides["lr"] / 2.0
        return train(config_path, config_overrides=overrides)


def _evaluate_best(config_path: str, train_result: Dict, results_out: str) -> Dict:
    """Evaluate whichever of the two checkpoints has better val_loss.

    For variants that save a best_joint_model, prefer it (post-warmup, joint
    loss was the selection metric). Otherwise fall back to best_time_model.
    """
    ckpt = train_result.get("best_joint_ckpt") or train_result.get("best_time_ckpt")
    if ckpt is None:
        raise RuntimeError(f"No checkpoint produced for {config_path}")
    return evaluate(
        config_path,
        ckpt,
        results_path=results_out,
        title=f"eval {os.path.basename(os.path.dirname(ckpt))}",
    )


def _fmt(x: Optional[float]) -> str:
    if x is None:
        return "  N/A "
    return f"{x:.4f}"


def _print_table(rows: List[Dict]) -> str:
    header = (
        "Model                  | OTD    | RMSE   | Mark Acc | Joint OTD"
    )
    sep = "-" * 23 + "|" + "-" * 8 + "|" + "-" * 8 + "|" + "-" * 10 + "|" + "-" * 10
    lines = [
        "=" * 60,
        "ABLATION STUDY - StackOverflow Dataset",
        "=" * 60,
        header,
        sep,
        f"{'EventFlow (unmarked)*':22} | {'~0.200':<6} | {'-':<6} | {'N/A':<8} | {'N/A':<8}",
    ]
    for r in rows:
        mark_acc = _fmt(r["mark_accuracy"]) if r["reports_marks"] else "N/A    "
        joint = _fmt(r["joint_otd"]) if r["reports_marks"] else "N/A    "
        lines.append(
            f"{r['pretty']:22} | {_fmt(r['otd']):<6} | {_fmt(r['rmse']):<6} "
            f"| {mark_acc:<8} | {joint:<8}"
        )
    lines += [sep, "* from original paper", "=" * 60]
    out = "\n".join(lines)
    print(out)
    return out


def run_ablation_study() -> List[Dict]:
    os.chdir(ROOT)  # so relative data paths resolve
    rows: List[Dict] = []
    for variant, cfg, ckpt_dir, pretty, reports_marks in VARIANTS:
        print("\n" + "#" * 72)
        print(f"# ABLATION: {variant} ({pretty})")
        print("#" * 72)

        results_out = os.path.join(
            ROOT, "evaluation", f"ablation_{variant}.json"
        )
        best_time_ckpt = os.path.join(ckpt_dir, "best_time_model.pt")
        best_joint_ckpt = os.path.join(ckpt_dir, "best_joint_model.pt")

        # Resume: if both a checkpoint and results JSON already exist, skip.
        if os.path.exists(results_out) and (
            os.path.exists(best_time_ckpt) or os.path.exists(best_joint_ckpt)
        ):
            print(f"[ablation] {variant}: results JSON and checkpoint exist — "
                  f"loading cached metrics from {results_out}")
            with open(results_out, "r") as f:
                metrics = json.load(f)
        else:
            # If a checkpoint exists but results don't, skip training and only evaluate.
            if os.path.exists(best_joint_ckpt) or os.path.exists(best_time_ckpt):
                print(f"[ablation] {variant}: checkpoint exists — skipping train, "
                      "only running eval")
                train_result = {
                    "best_time_ckpt": best_time_ckpt if os.path.exists(best_time_ckpt) else None,
                    "best_joint_ckpt": best_joint_ckpt if os.path.exists(best_joint_ckpt) else None,
                }
            else:
                train_result = _try_train(cfg, ckpt_dir)

            metrics = _evaluate_best(cfg, train_result, results_out)

        rows.append({
            "variant": variant,
            "pretty": pretty,
            "reports_marks": reports_marks,
            "otd": metrics.get("otd"),
            "rmse": metrics.get("rmse"),
            "mark_accuracy": metrics.get("mark_accuracy") if reports_marks else None,
            "joint_otd": metrics.get("joint_otd") if reports_marks else None,
            "checkpoint": metrics.get("checkpoint"),
        })

    # Reorder rows for the final table: no_mark → independent → no_hawkes → full
    order = ["no_mark", "independent", "no_hawkes", "full"]
    rows_sorted = sorted(rows, key=lambda r: order.index(r["variant"]))

    table_txt = _print_table(rows_sorted)

    json_path = os.path.join(ROOT, "evaluation", "ablation_results.json")
    with open(json_path, "w") as f:
        json.dump(rows_sorted, f, indent=2)
    print(f"Saved JSON to {json_path}")

    txt_path = os.path.join(ROOT, "evaluation", "ablation_results.txt")
    with open(txt_path, "w") as f:
        f.write(table_txt + "\n")
    print(f"Saved TXT  to {txt_path}")
    return rows_sorted


if __name__ == "__main__":
    run_ablation_study()
