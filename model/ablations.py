"""Ablation variants of MarkedEventFlow for paper-style ablation studies.

Each variant keeps the forward/sample contract of MarkedEventFlow so the
existing training/evaluation loops work unchanged:

    forward(history_times, history_marks, target_times, target_marks, mask)
        -> {"L_time", "L_mark", "L_total"}

    sample(history_times, history_marks, mask, n_steps=100)
        -> (predicted_times, predicted_marks)

Variants
--------
AblationNoHawkes
    Drops HawkesInfluence. Encoder consumes only time + mark embeddings; all
    other components (VectorFieldNet, RateMatrixNet, losses) are identical.

AblationNoMark
    Drops the discrete mark head completely. Pure event-time flow. `L_mark`
    is returned as zero and `sample` returns a dummy mark tensor so the
    evaluation pipeline is format-compatible. Mark metrics are meaningless
    for this variant.

AblationIndependent
    Time is predicted by flow matching (unchanged). Marks are predicted by a
    vanilla MLP classifier on the history context — no CTMC, no coupling to
    the flow state. Training and sampling treat the two heads as independent.
"""

import math
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .continuous_flow import VectorFieldNet, flow_matching_loss, sample_reference
    from .discrete_flow import RateMatrixNet, discrete_flow_loss
    from .encoder import HawkesInfluence, TransformerEncoder, get_sinusoidal_embedding
except ImportError:
    sys.path.insert(
        0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    )
    from marked_eventflow.model.continuous_flow import (
        VectorFieldNet,
        flow_matching_loss,
        sample_reference,
    )
    from marked_eventflow.model.discrete_flow import RateMatrixNet, discrete_flow_loss
    from marked_eventflow.model.encoder import (
        HawkesInfluence,
        TransformerEncoder,
        get_sinusoidal_embedding,
    )


class _TransformerEncoderNoHawkes(nn.Module):
    """Like TransformerEncoder but consumes only time + mark features."""

    def __init__(
        self,
        K: int,
        d_model: int = 256,
        n_heads: int = 4,
        n_layers: int = 4,
        d_ff: int = 512,
        dropout: float = 0.1,
        time_dim: int = 64,
        mark_dim: int = 64,
    ):
        super().__init__()
        self.K = K
        self.d_model = d_model
        self.time_dim = time_dim
        self.mark_dim = mark_dim

        self.mark_emb = nn.Embedding(K, mark_dim)
        self.input_proj = nn.Linear(time_dim + mark_dim, d_model)

        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            batch_first=True,
            activation="relu",
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=n_layers)

    def forward(
        self,
        times: torch.Tensor,
        marks: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        time_emb = get_sinusoidal_embedding(times, self.time_dim)
        mark_emb = self.mark_emb(marks.clamp(min=0))
        x = torch.cat([time_emb, mark_emb], dim=-1)
        x = self.input_proj(x)

        key_padding_mask = ~mask
        out = self.transformer(x, src_key_padding_mask=key_padding_mask)

        mask_f = mask.to(out.dtype).unsqueeze(-1)
        pooled = (out * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
        return pooled


def _odeint_sample_times(vector_field, context, n_events, n_steps):
    """Shared time-sampling helper: Euler ODE integration from the reference."""
    from torchdiffeq import odeint

    B = context.size(0)
    device = context.device
    dtype = context.dtype

    x0 = sample_reference(n_events, horizon=1.0, batch_size=B).to(device).to(dtype)

    def ode_func(s, x):
        s_batch = s.reshape(1, 1).expand(x.size(0), 1).to(x.dtype)
        return vector_field(x, s_batch, context)

    ts = torch.linspace(0.0, 1.0, n_steps, device=device, dtype=dtype)
    traj = odeint(ode_func, x0, ts, method="euler")
    return traj[-1]  # (B, N)


# ---------------------------------------------------------------------------
# 1) No Hawkes
# ---------------------------------------------------------------------------

class AblationNoHawkes(nn.Module):
    """MarkedEventFlow with the Hawkes influence branch removed."""

    def __init__(
        self,
        n_marks: int,
        n_events: int,
        d_model: int = 256,
        lambda_mark: float = 1.0,
    ):
        super().__init__()
        self.n_marks = n_marks
        self.n_events = n_events
        self.d_model = d_model
        self.lambda_mark = lambda_mark

        self.encoder = _TransformerEncoderNoHawkes(n_marks, d_model)
        self.vector_field = VectorFieldNet(n_events, d_model)
        self.rate_matrix_net = RateMatrixNet(n_marks, d_model)

    def encode_history(self, history_times, history_marks, padding_mask):
        return self.encoder(history_times, history_marks, padding_mask)

    def forward(
        self,
        history_times,
        history_marks,
        target_times,
        target_marks,
        padding_mask,
    ):
        B = history_times.size(0)
        context = self.encode_history(history_times, history_marks, padding_mask)

        x0 = sample_reference(
            self.n_events, horizon=1.0, batch_size=B
        ).to(context.device).to(context.dtype)
        L_time = flow_matching_loss(x0, target_times, context, self.vector_field)

        s = torch.rand(B, 1, device=context.device, dtype=context.dtype)
        L_mark = discrete_flow_loss(
            target_marks, s, context, self.rate_matrix_net, self.n_marks
        )

        L_total = L_time + self.lambda_mark * L_mark
        return {"L_time": L_time, "L_mark": L_mark, "L_total": L_total}

    @torch.no_grad()
    def sample(self, history_times, history_marks, padding_mask, n_steps: int = 100):
        B = history_times.size(0)
        N = self.n_events
        context = self.encode_history(history_times, history_marks, padding_mask)
        device = context.device
        dtype = context.dtype

        predicted_times = _odeint_sample_times(self.vector_field, context, N, n_steps)

        dt = 1.0 / n_steps
        k = torch.randint(0, self.n_marks, (B, N), device=device)
        ctx_per_event = (
            context.unsqueeze(1).expand(B, N, self.d_model).reshape(B * N, self.d_model)
        )
        for step in range(n_steps):
            s_val = step * dt
            k_flat = k.reshape(-1)
            s_flat = torch.full((B * N, 1), s_val, device=device, dtype=dtype)
            R = self.rate_matrix_net(k_flat, s_flat, ctx_per_event)
            idx = torch.arange(B * N, device=device)
            logits = R[idx, k_flat, :]
            probs = F.softmax(logits, dim=-1)
            k_flat = torch.multinomial(probs, 1).squeeze(-1)
            k = k_flat.reshape(B, N)
        return predicted_times, k


# ---------------------------------------------------------------------------
# 2) No Mark
# ---------------------------------------------------------------------------

class AblationNoMark(nn.Module):
    """MarkedEventFlow with the discrete mark head removed — time only."""

    def __init__(
        self,
        n_marks: int,
        n_events: int,
        d_model: int = 256,
        lambda_mark: float = 0.0,  # ignored
    ):
        super().__init__()
        self.n_marks = n_marks
        self.n_events = n_events
        self.d_model = d_model
        self.lambda_mark = 0.0

        self.hawkes = HawkesInfluence(n_marks)
        self.encoder = TransformerEncoder(n_marks, d_model)
        self.vector_field = VectorFieldNet(n_events, d_model)

    def encode_history(self, history_times, history_marks, padding_mask):
        hawkes_influence = self.hawkes.compute_influence_batch(
            history_times, history_marks, padding_mask
        )
        return self.encoder(history_times, history_marks, hawkes_influence, padding_mask)

    def forward(
        self,
        history_times,
        history_marks,
        target_times,
        target_marks,
        padding_mask,
    ):
        B = history_times.size(0)
        context = self.encode_history(history_times, history_marks, padding_mask)

        x0 = sample_reference(
            self.n_events, horizon=1.0, batch_size=B
        ).to(context.device).to(context.dtype)
        L_time = flow_matching_loss(x0, target_times, context, self.vector_field)

        zero = torch.zeros((), device=context.device, dtype=context.dtype)
        return {"L_time": L_time, "L_mark": zero, "L_total": L_time}

    @torch.no_grad()
    def sample(self, history_times, history_marks, padding_mask, n_steps: int = 100):
        B = history_times.size(0)
        N = self.n_events
        context = self.encode_history(history_times, history_marks, padding_mask)
        predicted_times = _odeint_sample_times(self.vector_field, context, N, n_steps)
        # Dummy marks: zeros. Evaluation will produce a mark_accuracy value but
        # it should be treated as N/A for this variant.
        predicted_marks = torch.zeros(B, N, dtype=torch.long, device=context.device)
        return predicted_times, predicted_marks


# ---------------------------------------------------------------------------
# 3) Independent (MLP mark classifier, no CTMC coupling)
# ---------------------------------------------------------------------------

class AblationIndependent(nn.Module):
    """Time via flow matching; marks via a plain MLP classifier on context."""

    def __init__(
        self,
        n_marks: int,
        n_events: int,
        d_model: int = 256,
        lambda_mark: float = 1.0,
        hidden: int = 512,
    ):
        super().__init__()
        self.n_marks = n_marks
        self.n_events = n_events
        self.d_model = d_model
        self.lambda_mark = lambda_mark

        self.hawkes = HawkesInfluence(n_marks)
        self.encoder = TransformerEncoder(n_marks, d_model)
        self.vector_field = VectorFieldNet(n_events, d_model)

        # Per-event independent classifier: context (B, D) -> (B, N*K)
        self.mark_head = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, n_events * n_marks),
        )

    def encode_history(self, history_times, history_marks, padding_mask):
        hawkes_influence = self.hawkes.compute_influence_batch(
            history_times, history_marks, padding_mask
        )
        return self.encoder(history_times, history_marks, hawkes_influence, padding_mask)

    def _mark_logits(self, context):
        B = context.size(0)
        return self.mark_head(context).view(B, self.n_events, self.n_marks)

    def forward(
        self,
        history_times,
        history_marks,
        target_times,
        target_marks,
        padding_mask,
    ):
        B = history_times.size(0)
        context = self.encode_history(history_times, history_marks, padding_mask)

        x0 = sample_reference(
            self.n_events, horizon=1.0, batch_size=B
        ).to(context.device).to(context.dtype)
        L_time = flow_matching_loss(x0, target_times, context, self.vector_field)

        logits = self._mark_logits(context)  # (B, N, K)
        L_mark = F.cross_entropy(
            logits.reshape(-1, self.n_marks), target_marks.reshape(-1)
        )

        L_total = L_time + self.lambda_mark * L_mark
        return {"L_time": L_time, "L_mark": L_mark, "L_total": L_total}

    @torch.no_grad()
    def sample(self, history_times, history_marks, padding_mask, n_steps: int = 100):
        B = history_times.size(0)
        N = self.n_events
        context = self.encode_history(history_times, history_marks, padding_mask)
        predicted_times = _odeint_sample_times(self.vector_field, context, N, n_steps)

        logits = self._mark_logits(context)   # (B, N, K)
        predicted_marks = logits.argmax(dim=-1)
        return predicted_times, predicted_marks


MODEL_REGISTRY = {
    "full": None,  # resolved in training.train to avoid circular import
    "no_hawkes": AblationNoHawkes,
    "no_mark": AblationNoMark,
    "independent": AblationIndependent,
}


if __name__ == "__main__":
    torch.manual_seed(0)
    n_marks, n_events, B, L = 22, 10, 4, 20

    history_times, _ = torch.sort(torch.rand(B, L), dim=-1)
    history_marks = torch.randint(0, n_marks, (B, L))
    target_times, _ = torch.sort(torch.rand(B, n_events), dim=-1)
    target_marks = torch.randint(0, n_marks, (B, n_events))
    padding_mask = torch.ones(B, L, dtype=torch.bool)

    for name, cls in [
        ("AblationNoHawkes", AblationNoHawkes),
        ("AblationNoMark", AblationNoMark),
        ("AblationIndependent", AblationIndependent),
    ]:
        m = cls(n_marks=n_marks, n_events=n_events)
        losses = m(history_times, history_marks, target_times, target_marks, padding_mask)
        for k, v in losses.items():
            assert torch.isfinite(v), f"{name}.{k} not finite"
        pt, pm = m.sample(history_times, history_marks, padding_mask, n_steps=20)
        assert pt.shape == (B, n_events) and pm.shape == (B, n_events)
        print(f"{name}: L_time={losses['L_time']:.4f} L_mark={losses['L_mark']:.4f} L_total={losses['L_total']:.4f} OK")
