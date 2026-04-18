#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")"

echo "[1/4] Installing requirements..."
pip install -r requirements.txt

echo "[2/4] Generating synthetic data..."
python data/download.py --synthetic

echo "[3/4] Running unit tests..."
python -m pytest tests/ -v

echo "[4/4] Training + evaluation on StackOverflow (synthetic)..."
python main.py --config configs/stackoverflow.yaml --mode both

echo "Done. Results: evaluation/results_best_time.json, evaluation/results_best_joint.json"
