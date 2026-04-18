"""Download the real StackOverflow TPP dataset (with synthetic fallback).

`download_real_data()` fetches the real StackOverflow marked-TPP dataset used
across the TPP literature (Du et al. 2016; Zuo et al. 2020; Shchur et al. 2020).
The original release lived on a now-permission-locked Google Drive link, and
the Transformer-Hawkes-Process GitHub copy was taken down, so we fall through
to the `shchur/ifl-tpp` mirror which holds the same 22-mark sequences.
"""

import os
import pickle
import tarfile
import numpy as np

K = 22  # number of mark types
N_SEQS = 1000
MIN_LEN = 10
MAX_LEN = 80
SPLITS = (0.6, 0.2, 0.2)


def simulate_hawkes_sequence(
    K: int,
    max_len: int,
    rng: np.random.Generator,
    mu: np.ndarray,
    alpha: np.ndarray,
    beta: float = 1.0,
    T_max: float = 100.0,
):
    """Simulate a multivariate Hawkes process via Ogata thinning.

    Intensity for mark k at time t:
        lambda_k(t) = mu_k + sum_{t_i < t} alpha[m_i, k] * exp(-beta*(t - t_i))
    """
    events = []  # list of (time, mark)
    t = 0.0
    # Track per-mark excitation state so we don't recompute over all history
    excit = np.zeros(K, dtype=np.float64)
    last_t = 0.0

    while len(events) < max_len and t < T_max:
        # Decay excitation to current time
        excit_now = excit * np.exp(-beta * (t - last_t))
        lam = mu + excit_now
        lam_sum = lam.sum()
        if lam_sum <= 0:
            break
        # Draw candidate waiting time
        u = rng.random()
        w = -np.log(u) / lam_sum
        t_candidate = t + w
        # Decay to candidate
        excit_cand = excit * np.exp(-beta * (t_candidate - last_t))
        lam_cand = mu + excit_cand
        lam_cand_sum = lam_cand.sum()
        # Thinning acceptance
        d = rng.random()
        if d * lam_sum <= lam_cand_sum:
            # Accept, sample mark
            probs = lam_cand / lam_cand_sum
            mark = int(rng.choice(K, p=probs))
            events.append((float(t_candidate), mark))
            # Update excitation: add row alpha[mark]
            excit = excit_cand + alpha[mark]
            last_t = t_candidate
        t = t_candidate

    return events


def generate_dataset(seed: int = 0):
    rng = np.random.default_rng(seed)
    # Baseline intensities
    mu = rng.uniform(0.05, 0.2, size=K)
    # Cross-excitation matrix alpha[i, j]: impact of event of type i on type j
    alpha = rng.uniform(0.0, 0.15, size=(K, K))
    # Make diagonal slightly stronger (self-excitation)
    alpha[np.arange(K), np.arange(K)] += rng.uniform(0.1, 0.3, size=K)
    beta = 1.0
    # Ensure sub-critical: spectral radius of alpha/beta < 1
    spec = np.max(np.abs(np.linalg.eigvals(alpha / beta)))
    if spec >= 0.9:
        alpha *= (0.8 / spec)

    all_sequences = []
    for _ in range(N_SEQS):
        target_len = int(rng.integers(MIN_LEN, MAX_LEN + 1))
        # Try simulating; if too short, retry with larger T_max
        seq = []
        T_max = 200.0
        attempts = 0
        while len(seq) < target_len and attempts < 5:
            seq = simulate_hawkes_sequence(
                K=K,
                max_len=target_len,
                rng=rng,
                mu=mu,
                alpha=alpha,
                beta=beta,
                T_max=T_max,
            )
            T_max *= 2
            attempts += 1
        # If still short, pad by resampling independent exponential times
        while len(seq) < MIN_LEN:
            last_t = seq[-1][0] if seq else 0.0
            last_t = last_t + float(rng.exponential(1.0))
            mark = int(rng.integers(0, K))
            seq.append((last_t, mark))
        # Trim to target_len at most
        seq = seq[:target_len]
        all_sequences.append(seq)

    # 60 / 20 / 20 split
    n = len(all_sequences)
    n_train = int(n * SPLITS[0])
    n_val = int(n * SPLITS[1])
    rng.shuffle(all_sequences)
    data = {
        "train": all_sequences[:n_train],
        "val": all_sequences[n_train : n_train + n_val],
        "test": all_sequences[n_train + n_val :],
        "K": K,
    }
    return data


def _try_gdown(url: str, output: str) -> bool:
    try:
        import gdown
    except ImportError:
        print("gdown not installed; skipping Google Drive attempt")
        return False
    try:
        result = gdown.download(url, output, quiet=False)
        return result is not None and os.path.exists(output) and os.path.getsize(output) > 0
    except Exception as e:
        print(f"gdown failed: {type(e).__name__}: {e}")
        return False


def _try_requests(url: str, output: str) -> bool:
    try:
        import requests
    except ImportError:
        print("requests not installed; skipping HTTP fallback")
        return False
    try:
        r = requests.get(url, timeout=120, stream=True)
        r.raise_for_status()
        with open(output, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 15):
                if chunk:
                    f.write(chunk)
        return os.path.exists(output) and os.path.getsize(output) > 0
    except Exception as e:
        print(f"HTTP download of {url} failed: {type(e).__name__}: {e}")
        if os.path.exists(output):
            os.remove(output)
        return False


def _seq_from_iflpp(entry: dict) -> list:
    """Convert one ifl-tpp sequence dict to a list of (time_since_start, mark) tuples."""
    t0 = float(entry["t_start"])
    times = entry["arrival_times"]
    marks = entry["marks"]
    return [(float(t) - t0, int(m)) for t, m in zip(times, marks)]


def download_real_data():
    """Fetch and extract the real StackOverflow TPP dataset.

    Tries the original Google Drive release first, then the alternative raw
    GitHub pickle the user suggested, then the maintained `shchur/ifl-tpp`
    mirror. Writes a normalized `data/stackoverflow_real.pkl` with the same
    shape the rest of the pipeline expects:

        {"train": [...], "val": [...], "test": [...], "K": int}

    where each sequence is a list of (time_since_start, mark) tuples.
    """
    data_dir = os.path.dirname(os.path.abspath(__file__))
    archive_path = os.path.join(data_dir, "stackoverflow.tar.gz")
    iflpp_path = os.path.join(data_dir, "stackoverflow_raw.pt")
    out_path = os.path.join(data_dir, "stackoverflow_real.pkl")

    # --- Attempt 1: the original Google Drive release (per user spec) ---
    gdrive_url = "https://drive.google.com/uc?id=0BwqmV0EcoUc8UklIR1BKV25YR1U"
    print("Attempt 1: Google Drive...")
    got_archive = _try_gdown(gdrive_url, archive_path)

    # --- Attempt 2: raw GitHub pickle suggested in user fallback ---
    thp_url = (
        "https://raw.githubusercontent.com/SimiaoZuo/"
        "Transformer-Hawkes-Process/master/data/stackoverflow/train.pkl"
    )
    got_thp = False
    if not got_archive:
        print("Attempt 2: Transformer-Hawkes-Process raw GitHub pickle...")
        thp_path = os.path.join(data_dir, "stackoverflow_thp_train.pkl")
        got_thp = _try_requests(thp_url, thp_path)
        if got_thp:
            archive_path = thp_path  # signal downstream to branch

    # --- Attempt 3: shchur/ifl-tpp mirror (known-good) ---
    got_iflpp = False
    if not got_archive and not got_thp:
        print("Attempt 3: shchur/ifl-tpp mirror...")
        iflpp_url = (
            "https://raw.githubusercontent.com/shchur/ifl-tpp/master/"
            "data/stack_overflow.pkl"
        )
        got_iflpp = _try_requests(iflpp_url, iflpp_path)

    # --- Extract / normalize ---
    if got_archive:
        print(f"Extracting {archive_path}...")
        with tarfile.open(archive_path) as tar:
            tar.extractall(data_dir)
        print("Listing extracted files:")
        extracted = []
        for root, _, files in os.walk(data_dir):
            for f in files:
                if "stack" in f.lower() or "train" in f.lower() or "dev" in f.lower() or "test" in f.lower():
                    extracted.append(os.path.join(root, f))
                    print(f"  {os.path.relpath(os.path.join(root, f), data_dir)}")
        # THP tarball layout: train.pkl / dev.pkl / test.pkl with dict
        # {"dim_process": K, "train" or "dev" or "test": [[{time_since_start, type_event}, ...], ...]}
        splits = {}
        K = 22
        for split_name, fname in [("train", "train.pkl"), ("val", "dev.pkl"), ("test", "test.pkl")]:
            p = os.path.join(data_dir, "data", "stackoverflow", fname) if os.path.exists(
                os.path.join(data_dir, "data", "stackoverflow", fname)
            ) else next((x for x in extracted if x.endswith(fname)), None)
            if p is None or not os.path.exists(p):
                raise FileNotFoundError(f"Expected {fname} in extracted archive")
            with open(p, "rb") as f:
                d = pickle.load(f, encoding="latin-1")
            K = int(d.get("dim_process", K))
            key = split_name if split_name in d else ("dev" if split_name == "val" else split_name)
            raw_seqs = d[key]
            norm = []
            for seq in raw_seqs:
                norm.append([(float(ev["time_since_start"]), int(ev["type_event"])) for ev in seq])
            splits[split_name] = norm
        splits["K"] = K

    elif got_thp:
        # Single train.pkl — we'll 60/20/20 split it.
        with open(archive_path, "rb") as f:
            d = pickle.load(f, encoding="latin-1")
        print("THP pickle top-level keys:", list(d.keys()))
        K = int(d.get("dim_process", 22))
        all_seqs_raw = d["train"]
        print("First raw event keys:", list(all_seqs_raw[0][0].keys()) if all_seqs_raw and all_seqs_raw[0] else None)
        all_seqs = [
            [(float(ev["time_since_start"]), int(ev["type_event"])) for ev in seq]
            for seq in all_seqs_raw
        ]
        rng = np.random.default_rng(0)
        rng.shuffle(all_seqs)
        n = len(all_seqs)
        n_tr = int(n * 0.6)
        n_va = int(n * 0.2)
        splits = {
            "train": all_seqs[:n_tr],
            "val": all_seqs[n_tr : n_tr + n_va],
            "test": all_seqs[n_tr + n_va :],
            "K": K,
        }

    elif got_iflpp:
        import torch
        d = torch.load(iflpp_path, weights_only=False)
        print("ifl-tpp pickle top-level keys:", list(d.keys()))
        seq0 = d["sequences"][0]
        print("First raw seq keys:", list(seq0.keys()))
        K = int(d["num_marks"])
        all_seqs = [_seq_from_iflpp(s) for s in d["sequences"]]
        rng = np.random.default_rng(0)
        rng.shuffle(all_seqs)
        n = len(all_seqs)
        n_tr = int(n * 0.6)
        n_va = int(n * 0.2)
        splits = {
            "train": all_seqs[:n_tr],
            "val": all_seqs[n_tr : n_tr + n_va],
            "test": all_seqs[n_tr + n_va :],
            "K": K,
        }

    else:
        raise RuntimeError(
            "All three download attempts failed. Check your internet connection "
            "or download the dataset manually into data/."
        )

    with open(out_path, "wb") as f:
        pickle.dump(splits, f)
    print(f"\nSaved real dataset to {out_path}")
    print(
        f"train={len(splits['train'])}, val={len(splits['val'])}, "
        f"test={len(splits['test'])}, K={splits['K']}"
    )
    print("First train sequence (full):")
    print(splits["train"][0])
    return splits


def _normalize_split_dict(train, val, test, K: int) -> dict:
    return {"train": train, "val": val, "test": test, "K": K}


def download_retweet():
    """Retweet TPP dataset (K=3 user types) from HuggingFace easytpp/retweet.

    Each HF json is a list of dicts with keys:
        dim_process, seq_idx, seq_len, time_since_start,
        time_since_last_event, type_event

    We coerce to the canonical `(time_since_start, mark)` tuple-list format.
    """
    data_dir = os.path.dirname(os.path.abspath(__file__))
    out_path = os.path.join(data_dir, "retweet_real.pkl")
    base = "https://huggingface.co/datasets/easytpp/retweet/resolve/main/"
    files = {"train": "train.json", "val": "dev.json", "test": "test.json"}
    splits = {}
    K = 3
    for split, fname in files.items():
        dest = os.path.join(data_dir, f"retweet_{fname}")
        print(f"Downloading retweet {fname}...")
        if not _try_requests(base + fname, dest):
            raise RuntimeError(f"Failed to download {base + fname}")
        import json
        with open(dest, "r") as f:
            raw = json.load(f)
        print(f"  retweet {split}: {len(raw)} sequences; first seq keys = "
              f"{sorted(raw[0].keys()) if raw else 'EMPTY'}")
        K = int(raw[0].get("dim_process", K)) if raw else K
        seqs = []
        for s in raw:
            times = s["time_since_start"]
            marks = s["type_event"]
            seqs.append([(float(t), int(m)) for t, m in zip(times, marks)])
        splits[split] = seqs

    out = _normalize_split_dict(splits["train"], splits["val"], splits["test"], K)
    with open(out_path, "wb") as f:
        pickle.dump(out, f)
    print(f"Saved retweet dataset to {out_path}")
    print(f"train={len(out['train'])}, val={len(out['val'])}, "
          f"test={len(out['test'])}, K={out['K']}")
    print("First train sequence (first 5 events):", out["train"][0][:5])
    return out


def _parse_tpp_txt_pair(event_lines, time_lines):
    """Parse matched event/time text files — one sequence per line."""
    seqs = []
    for ev_line, ti_line in zip(event_lines, time_lines):
        evs = [int(x) for x in ev_line.split()]
        tis = [float(x) for x in ti_line.split()]
        if len(evs) != len(tis):
            raise ValueError(f"event/time length mismatch: {len(evs)} vs {len(tis)}")
        seqs.append(list(zip(tis, evs)))
    return seqs


def download_mimic():
    """MIMIC-II TPP dataset (K=75 diagnosis categories).

    Uses fold 1 from dunan/NeuralPointProcess (Du et al. 2016), which holds
    matched space-separated text files of marks (`event-1-{split}.txt`) and
    timestamps (`time-1-{split}.txt`). We split train.txt into train/val
    (90/10) to get a three-way split.

    Marks in the raw files are 1-indexed and range 1..75; we reindex to 0..74
    so models with embedding tables sized K=75 work out of the box.
    """
    data_dir = os.path.dirname(os.path.abspath(__file__))
    out_path = os.path.join(data_dir, "mimic_real.pkl")
    base = (
        "https://raw.githubusercontent.com/dunan/NeuralPointProcess/"
        "master/data/real/mimic2/"
    )
    files = {
        "event_train": "event-1-train.txt",
        "time_train": "time-1-train.txt",
        "event_test": "event-1-test.txt",
        "time_test": "time-1-test.txt",
    }
    local = {}
    for key, fname in files.items():
        dest = os.path.join(data_dir, f"mimic_{fname}")
        print(f"Downloading mimic {fname}...")
        if not _try_requests(base + fname, dest):
            raise RuntimeError(f"Failed to download {base + fname}")
        local[key] = dest

    def _read_lines(p):
        with open(p, "r") as f:
            return [ln for ln in f.read().strip().splitlines() if ln.strip()]

    train_seqs = _parse_tpp_txt_pair(
        _read_lines(local["event_train"]), _read_lines(local["time_train"])
    )
    test_seqs = _parse_tpp_txt_pair(
        _read_lines(local["event_test"]), _read_lines(local["time_test"])
    )
    print(f"  mimic raw counts: train={len(train_seqs)} test={len(test_seqs)}")
    if train_seqs:
        ex_t, ex_m = train_seqs[0][0]
        print(f"  first train event: time={ex_t}, mark={ex_m}")

    # 1-index -> 0-index; also recompute K across train+test
    all_marks = set()
    for seq in train_seqs + test_seqs:
        all_marks.update(m for _, m in seq)
    max_mark = max(all_marks)
    min_mark = min(all_marks)
    # reindex
    def _shift(seq, base_idx):
        return [(t, m - base_idx) for t, m in seq]
    train_seqs = [_shift(s, min_mark) for s in train_seqs]
    test_seqs = [_shift(s, min_mark) for s in test_seqs]
    K = max_mark - min_mark + 1
    print(f"  mimic marks range [{min_mark}, {max_mark}] -> K={K} (0-indexed)")

    # 90/10 split of train -> train/val
    rng = np.random.default_rng(0)
    rng.shuffle(train_seqs)
    n_val = max(1, int(0.1 * len(train_seqs)))
    val_seqs = train_seqs[:n_val]
    new_train = train_seqs[n_val:]

    out = _normalize_split_dict(new_train, val_seqs, test_seqs, K)
    with open(out_path, "wb") as f:
        pickle.dump(out, f)
    print(f"Saved mimic dataset to {out_path}")
    print(f"train={len(out['train'])}, val={len(out['val'])}, "
          f"test={len(out['test'])}, K={out['K']}")
    print("First train sequence (first 5 events):", out["train"][0][:5])
    return out


def main():
    out_dir = os.path.dirname(os.path.abspath(__file__))
    out_path = os.path.join(out_dir, "stackoverflow_synthetic.pkl")
    data = generate_dataset(seed=0)
    with open(out_path, "wb") as f:
        pickle.dump(data, f)
    print(f"Saved synthetic dataset to {out_path}")
    print(
        f"train={len(data['train'])}, val={len(data['val'])}, test={len(data['test'])}, K={data['K']}"
    )
    sample = data["train"][0]
    print(f"Sample sequence (len={len(sample)}), first 5 events:")
    for t, m in sample[:5]:
        print(f"  t={t:.4f}, mark={m}")


def download_all():
    """Fetch all three real datasets used by the multi-dataset study."""
    print("\n=== StackOverflow ===")
    download_real_data()
    print("\n=== Retweet ===")
    download_retweet()
    print("\n=== MIMIC-II ===")
    download_mimic()


if __name__ == "__main__":
    import sys
    args = sys.argv[1:]
    if not args:
        download_all()
    elif args[0] == "--real":
        download_real_data()
    elif args[0] == "--retweet":
        download_retweet()
    elif args[0] == "--mimic":
        download_mimic()
    elif args[0] == "--synthetic":
        main()
    elif args[0] == "--all":
        download_all()
    else:
        print(f"Unknown argument: {args[0]}")
        print("Usage: python data/download.py [--all|--real|--retweet|--mimic|--synthetic]")
        sys.exit(2)
