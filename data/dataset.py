"""TPP dataset and collate function for the StackOverflow marked TPP dataset.

Accepts the real StackOverflow dataset produced by
`data.download.download_real_data()` or the synthetic fallback from
`data.download.main()`. Both are stored as a pickle with the shape

    {"train": [...], "val": [...], "test": [...], "K": int}

where each sequence is a list of (time_since_start, mark) tuples.
"""

import pickle
from typing import List, Tuple

import torch
from torch.utils.data import Dataset


class TPPDataset(Dataset):
    """Marked temporal point process dataset.

    Each item is a split of one sequence into history / target:
        history = first 80% of events
        target  = last 20% of events

    Times are normalized per sequence to [0, 1] using t_max of the full sequence.
    """

    def __init__(self, sequences: List[List[Tuple[float, int]]], history_frac: float = 0.8):
        self.sequences = sequences
        self.history_frac = history_frac

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int):
        seq = self.sequences[idx]
        times = torch.tensor([t for t, _ in seq], dtype=torch.float32)
        marks = torch.tensor([m for _, m in seq], dtype=torch.long)

        # Normalize times to [0, 1]
        t_max = float(times[-1].item()) if len(times) > 0 else 1.0
        if t_max <= 0:
            t_max = 1.0
        times = times / t_max

        n = len(seq)
        split = max(1, int(n * self.history_frac))
        split = min(split, n - 1) if n > 1 else split

        history_times = times[:split]
        history_marks = marks[:split]
        target_times = times[split:]
        target_marks = marks[split:]
        return history_times, history_marks, target_times, target_marks


def collate_fn(batch):
    """Pad variable-length sequences and produce attention masks.

    Returns a dict with:
        history_times:  (B, H)
        history_marks:  (B, H)   long, padded with 0
        history_mask:   (B, H)   bool, True where valid
        target_times:   (B, T)
        target_marks:   (B, T)
        target_mask:    (B, T)
    """
    htimes, hmarks, ttimes, tmarks = zip(*batch)
    B = len(batch)
    H = max(x.size(0) for x in htimes)
    T = max(x.size(0) for x in ttimes)

    h_times = torch.zeros(B, H, dtype=torch.float32)
    h_marks = torch.zeros(B, H, dtype=torch.long)
    h_mask = torch.zeros(B, H, dtype=torch.bool)

    t_times = torch.zeros(B, T, dtype=torch.float32)
    t_marks = torch.zeros(B, T, dtype=torch.long)
    t_mask = torch.zeros(B, T, dtype=torch.bool)

    for i in range(B):
        hi = htimes[i].size(0)
        ti = ttimes[i].size(0)
        h_times[i, :hi] = htimes[i]
        h_marks[i, :hi] = hmarks[i]
        h_mask[i, :hi] = True
        t_times[i, :ti] = ttimes[i]
        t_marks[i, :ti] = tmarks[i]
        t_mask[i, :ti] = True

    return {
        "history_times": h_times,
        "history_marks": h_marks,
        "history_mask": h_mask,
        "target_times": t_times,
        "target_marks": t_marks,
        "target_mask": t_mask,
    }


def load_splits(pkl_path: str, verbose: bool = False):
    """Load the TPP dataset pickle and return TPPDataset splits.

    Works with both the synthetic and real pickles (identical shape). If the
    pickle contains raw list-of-event-dict sequences (as distributed by the
    Transformer-Hawkes-Process repo), we coerce them to (time, mark) tuples.
    """
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)

    def _coerce(seqs):
        if not seqs:
            return seqs
        first_ev = seqs[0][0] if seqs[0] else None
        if isinstance(first_ev, dict):
            if verbose:
                print(f"  per-event dict keys: {sorted(first_ev.keys())}")
            tkey = "time_since_start" if "time_since_start" in first_ev else "time"
            mkey = "type_event" if "type_event" in first_ev else "mark"
            return [[(float(ev[tkey]), int(ev[mkey])) for ev in seq] for seq in seqs]
        return seqs

    for split in ("train", "val", "test"):
        data[split] = _coerce(data[split])

    if verbose:
        ex = data["train"][0][:3]
        print(f"  first train seq (first 3 events) -> {ex}")

    return {
        "train": TPPDataset(data["train"]),
        "val": TPPDataset(data["val"]),
        "test": TPPDataset(data["test"]),
        "K": data.get("K"),
    }
