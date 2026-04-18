import torch

from marked_eventflow.model.encoder import HawkesInfluence, TransformerEncoder


def test_hawkes_output_shape():
    K = 22
    hawkes = HawkesInfluence(K)
    history_times = torch.tensor([0.1, 0.3, 0.6, 0.9])
    history_marks = torch.tensor([1, 5, 10, 3])
    query_time = torch.tensor(1.0)
    H = hawkes.compute_influence(history_times, history_marks, query_time)
    assert H.shape == (K, K)


def test_encoder_output_shape():
    K = 22
    B, L = 3, 8
    enc = TransformerEncoder(K=K)
    hawkes = HawkesInfluence(K)
    times, _ = torch.sort(torch.rand(B, L), dim=-1)
    marks = torch.randint(0, K, (B, L))
    mask = torch.ones(B, L, dtype=torch.bool)
    h_inf = hawkes.compute_influence_batch(times, marks, mask)
    ctx = enc(times, marks, h_inf, mask)
    assert ctx.shape == (B, 256)


def test_no_nan():
    K = 22
    B, L = 2, 6
    enc = TransformerEncoder(K=K)
    hawkes = HawkesInfluence(K)
    torch.manual_seed(0)
    times, _ = torch.sort(torch.rand(B, L), dim=-1)
    marks = torch.randint(0, K, (B, L))
    mask = torch.ones(B, L, dtype=torch.bool)
    h_inf = hawkes.compute_influence_batch(times, marks, mask)
    ctx = enc(times, marks, h_inf, mask)
    assert torch.isfinite(ctx).all()
