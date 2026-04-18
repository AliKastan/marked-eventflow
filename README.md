# Marked EventFlow

## About
Developed as an independent research project extending EventFlow
(Kerrigan et al. 2024) to marked TPPs. Author: Ali Kastan, Berkeley City
College.

## What this is

Marked EventFlow extends **EventFlow** (Kerrigan et al. 2024) from unmarked to
**marked** temporal point processes: it jointly generates the *when* (event
times) and the *what* (event types / marks) of future events given a history.
Event times are modelled with continuous flow matching (an ODE transport from
a reference process to the data distribution, Lipman et al. 2023). Event marks
are modelled with discrete flow matching (a continuous-time Markov chain
transport over the mark simplex, Campbell et al. 2024). The two heads share a
transformer encoder over the event history that is augmented with a learned
Hawkes influence matrix — a (K×K) per-event feature capturing pairwise
mark-to-mark excitation and decay. This project ships the full training /
evaluation / ablation pipeline, including three ablation variants and
multi-dataset evaluation on StackOverflow, MIMIC-II, and Retweet.

## Method
- **Continuous flow matching** for event times (ODE-based transport).
- **Discrete flow matching** for event marks (CTMC-based transport, Campbell et al. 2024).
- **Hawkes influence matrix** encoding cross-type dependencies in the transformer context.

## Installation
```bash
pip install -r requirements.txt
```
All packages are pinned in `requirements.txt`.

## Data

> **By default the pipeline runs on synthetic StackOverflow-format data.** Real
> datasets must be downloaded separately — no data files are committed to the
> repo (see `.gitignore`).

| Command | What it does |
|---|---|
| `python data/download.py --synthetic` | Generate the synthetic StackOverflow pickle used for quick smoke tests. |
| `python data/download.py --real` | Fetch the real **StackOverflow** TPP dataset (K=22, ~6.6k seqs). |
| `python data/download.py --retweet` | Fetch **Retweet** from HuggingFace easytpp (K=3, ~24k seqs). |
| `python data/download.py --mimic` | Fetch **MIMIC-II** TPP fold from dunan/NeuralPointProcess (K=75, ~650 seqs). |
| `python data/download.py --all` | Download all three real datasets. |

Download notes:
- The StackOverflow Google-Drive release referenced in older papers is
  permission-locked; we fall through to the maintained `shchur/ifl-tpp`
  mirror automatically.
- MIMIC-II marks in the source repo are 1-indexed; we reindex to 0..74.

## Configs
- `configs/stackoverflow.yaml` — full model, real StackOverflow.
- `configs/ablation_no_hawkes.yaml`, `configs/ablation_no_mark.yaml`,
  `configs/ablation_independent.yaml` — three ablation variants.
- `configs/mimic.yaml`, `configs/retweet.yaml` — MIMIC-II and Retweet.

Switch variant by setting `model_type` in the config: `full`, `no_hawkes`,
`no_mark`, or `independent`.

## Training
```bash
python main.py --config configs/stackoverflow.yaml --mode train
```
Two checkpoints are saved:
- `best_time_model.pt` — lowest val `L_time` (used for early stopping).
- `best_joint_model.pt` — lowest val `L_total` after the lambda warmup completes.

## Evaluation
```bash
python main.py --config configs/stackoverflow.yaml --mode eval
```
With no `--checkpoint`, both checkpoints are evaluated.

## Full pipeline
```bash
python main.py --config configs/stackoverflow.yaml --mode both
```

## Ablation study
```bash
python evaluation/ablation_study.py
```
Trains all four variants on StackOverflow and emits
`evaluation/ablation_results.{json,txt}`. Re-entrant: if a variant's
checkpoint and results JSON already exist, it is skipped.

## Multi-dataset evaluation
```bash
python evaluation/multi_dataset_eval.py
```
Trains the full model on StackOverflow, MIMIC-II, and Retweet and emits
`evaluation/multi_dataset_results.{json,txt}`.

## Windows one-shot driver
```bat
run_full_study.bat
```
Installs deps, downloads all three datasets, runs tests, then runs the
ablation study followed by the multi-dataset eval.

## Results

### Ablation study (StackOverflow)

| Model | OTD ↓ | RMSE ↓ | Mark Acc ↑ | Joint OTD ↓ |
|---|---:|---:|---:|---:|
| EventFlow (unmarked)¹ | ~0.200 | — | N/A | N/A |
| No Mark (time only)² | 0.0923 | 0.0838 | N/A | N/A |
| Independent heads² | 0.0960 | 0.0864 | 0.3957 | 0.6809 |
| No Hawkes (joint flow) | 0.0619 | 0.0543 | 0.3262 | 0.4243 |
| **Full Model (ours)** | 0.0685 | 0.0562 | 0.3315 | 0.4389 |

¹ Reported in the original EventFlow paper (unmarked model, not run here).
² Trained with a reduced budget (`max_epochs=10`, `batch_size=64`) — see the
note at the bottom.

### Multi-dataset (full model)

| Dataset | Seqs train/val/test | K | OTD ↓ | RMSE ↓ | Mark Acc ↑ | Joint OTD ↓ |
|---|---:|---:|---:|---:|---:|---:|
| StackOverflow | 3979 / 1326 / 1328 | 22 | 0.0829 | 0.0732 | 0.3358 | 0.4720 |
| MIMIC-II | 527 / 58 / 65 | 75 | 0.6923 | 0.1843 | 0.3750 | 1.3231 |
| Retweet | 20000 / 2000 / 2000 | 3 | 0.1880 | 0.1222 | 0.5541 | 0.3899 |

All multi-dataset numbers are at `max_epochs=10` for wall-clock reasons.
MIMIC-II OTD is dominated by very short sequences (avg 3.7 events) — the
metric is not directly comparable across datasets.

### Caveats
- The Ablation comparison above is **not fully apples-to-apples**: `full` and
  `no_hawkes` trained 50 epochs, while `independent` and `no_mark` trained 10
  epochs at `batch_size=64`. To publish, re-run all four with an identical
  budget and multiple seeds.
- The `no_hawkes < full` gap on OTD/RMSE is suggestive but not conclusive
  under the current training regime.

## Reproducibility
Results obtained on CPU (Intel). StackOverflow ablation: ~6h. Multi-dataset:
~2h. Random seed: 42.

## Directory layout
```
marked_eventflow/
├── configs/                # per-experiment YAML configs
├── data/                   # download.py + dataset loader (data files gitignored)
├── model/                  # encoder, continuous/discrete flow heads, ablations
├── training/               # train loop, loss schedule
├── evaluation/             # evaluate, metrics, ablation_study, multi_dataset_eval
├── tests/                  # unit tests
├── main.py
├── run.bat                 # single-config runner
├── run_full_study.bat      # full study runner (all datasets, ablation, multi-dataset)
├── requirements.txt        # pinned versions
└── README.md
```

## References
- Kerrigan et al. 2024: EventFlow (arXiv:2410.07430)
- Campbell et al. 2024: Discrete Flow Matching
- Lipman et al. 2023: Flow Matching for Generative Modeling
- Du et al. 2016: Recurrent Marked Temporal Point Processes (StackOverflow, MIMIC-II)
- Zuo et al. 2020: Transformer Hawkes Process
- Shchur et al. 2020: IFL-TPP (StackOverflow mirror)
