"""Train + evaluate the full MarkedEventFlow on StackOverflow, MIMIC-II, Retweet."""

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


DATASETS = [
    # display_name, config_path, ckpt_dir
    ("StackOverflow", os.path.join(ROOT, "configs", "stackoverflow.yaml"), "checkpoints/md_stackoverflow"),
    ("MIMIC-II",      os.path.join(ROOT, "configs", "mimic.yaml"),         "checkpoints/md_mimic"),
    ("Retweet",       os.path.join(ROOT, "configs", "retweet.yaml"),       "checkpoints/md_retweet"),
]


COMMON_OVERRIDES = {
    "lr": 3.0e-4,
    "max_epochs": 10,
    "warmup_epochs": 10,
    "model_type": "full",
}


def _try_train(config_path: str, ckpt_dir: str) -> Dict:
    overrides = dict(COMMON_OVERRIDES)
    overrides["ckpt_dir"] = ckpt_dir
    try:
        result = train(config_path, config_overrides=overrides)
        val = result.get("best_time_val", float("inf"))
        if val is None or not math.isfinite(val):
            raise RuntimeError(f"best_time_val non-finite ({val!r})")
        return result
    except Exception as e:
        print(f"[multi-dataset] initial train failed ({type(e).__name__}: {e}); "
              "retrying with lr / 2")
        traceback.print_exc()
        overrides["lr"] = overrides["lr"] / 2.0
        return train(config_path, config_overrides=overrides)


def _fmt(x: Optional[float]) -> str:
    if x is None:
        return "  N/A "
    return f"{x:.4f}"


def _print_table(rows: List[Dict]) -> str:
    header = "Dataset       | OTD    | RMSE   | Mark Acc | Joint OTD"
    sep = "-" * 14 + "|" + "-" * 8 + "|" + "-" * 8 + "|" + "-" * 10 + "|" + "-" * 10
    lines = [
        "=" * 60,
        "MULTI-DATASET RESULTS - Full Marked EventFlow",
        "=" * 60,
        header,
        sep,
    ]
    for r in rows:
        lines.append(
            f"{r['name']:<13} | {_fmt(r['otd']):<6} | {_fmt(r['rmse']):<6} "
            f"| {_fmt(r['mark_accuracy']):<8} | {_fmt(r['joint_otd']):<8}"
        )
    lines += [sep, "=" * 60]
    out = "\n".join(lines)
    print(out)
    return out


def run_multi_dataset() -> List[Dict]:
    os.chdir(ROOT)
    rows: List[Dict] = []
    for name, cfg, ckpt_dir in DATASETS:
        print("\n" + "#" * 72)
        print(f"# DATASET: {name}")
        print("#" * 72)

        train_result = _try_train(cfg, ckpt_dir)
        ckpt = train_result.get("best_joint_ckpt") or train_result.get("best_time_ckpt")
        if ckpt is None:
            raise RuntimeError(f"No checkpoint produced for {name}")

        safe_name = name.lower().replace(" ", "_").replace("-", "_")
        results_out = os.path.join(ROOT, "evaluation", f"md_{safe_name}.json")
        metrics = evaluate(
            cfg,
            ckpt,
            results_path=results_out,
            title=f"multi-dataset {name}",
        )

        rows.append({
            "name": name,
            "otd": metrics.get("otd"),
            "rmse": metrics.get("rmse"),
            "mark_accuracy": metrics.get("mark_accuracy"),
            "joint_otd": metrics.get("joint_otd"),
            "checkpoint": metrics.get("checkpoint"),
        })

    table_txt = _print_table(rows)

    json_path = os.path.join(ROOT, "evaluation", "multi_dataset_results.json")
    with open(json_path, "w") as f:
        json.dump(rows, f, indent=2)
    print(f"Saved JSON to {json_path}")

    txt_path = os.path.join(ROOT, "evaluation", "multi_dataset_results.txt")
    with open(txt_path, "w") as f:
        f.write(table_txt + "\n")
    print(f"Saved TXT  to {txt_path}")
    return rows


if __name__ == "__main__":
    run_multi_dataset()
