"""End-to-end Marked Event Flow model.

Combines:
    - HawkesInfluence    — pairwise mark-to-mark excitation features
    - TransformerEncoder — history -> context vector
    - VectorFieldNet     — continuous flow-matching over event times
    - RateMatrixNet      — CTMC discrete flow over event marks
"""

import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .continuous_flow import VectorFieldNet, flow_matching_loss, sample_reference
    from .discrete_flow import RateMatrixNet, discrete_flow_loss
    from .encoder import HawkesInfluence, TransformerEncoder
except ImportError:
    # Allow running as a standalone script (python model/marked_eventflow.py).
    sys.path.insert(
        0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    )
    from marked_eventflow.model.continuous_flow import (
        VectorFieldNet,
        flow_matching_loss,
        sample_reference,
    )
    from marked_eventflow.model.discrete_flow import RateMatrixNet, discrete_flow_loss
    from marked_eventflow.model.encoder import HawkesInfluence, TransformerEncoder


class MarkedEventFlow(nn.Module):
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

        self.hawkes = HawkesInfluence(n_marks)
        self.encoder = TransformerEncoder(n_marks, d_model)
        self.vector_field = VectorFieldNet(n_events, d_model)
        self.rate_matrix_net = RateMatrixNet(n_marks, d_model)

    def encode_history(
        self,
        history_times: torch.Tensor,
        history_marks: torch.Tensor,
        padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        hawkes_influence = self.hawkes.compute_influence_batch(
            history_times, history_marks, padding_mask
        )
        return self.encoder(history_times, history_marks, hawkes_influence, padding_mask)

    def forward(
        self,
        history_times: torch.Tensor,
        history_marks: torch.Tensor,
        target_times: torch.Tensor,
        target_marks: torch.Tensor,
        padding_mask: torch.Tensor,
    ):
        B = history_times.size(0)
        context = self.encode_history(history_times, history_marks, padding_mask)

        x0 = sample_reference(
            self.n_events, horizon=1.0, batch_size=B
        ).to(context.device).to(context.dtype)
        x1 = target_times
        L_time = flow_matching_loss(x0, x1, context, self.vector_field)

        s = torch.rand(B, 1, device=context.device, dtype=context.dtype)
        L_mark = discrete_flow_loss(
            target_marks, s, context, self.rate_matrix_net, self.n_marks
        )

        L_total = L_time + self.lambda_mark * L_mark
        return {"L_time": L_time, "L_mark": L_mark, "L_total": L_total}

    @torch.no_grad()
    def sample(
        self,
        history_times: torch.Tensor,
        history_marks: torch.Tensor,
        padding_mask: torch.Tensor,
        n_steps: int = 100,
    ):
        """Generate (times, marks) conditioned on history.

        Times are integrated with an Euler solver on the learned vector field
        (continuous flow matching). Marks are advanced with an
        **Euler–Maruyama discretisation of the CTMC**: at each step of size
        `dt = 1 / n_steps` the learned rate matrix `R(k, s, ctx)` is used to
        build a local transition distribution

            P(k -> j) =   R[k, j] * dt          for j != k
            P(k -> k) = 1 + R[k, k] * dt        (stay probability)

        which is clamped to non-negative values and renormalised before the
        next state is sampled with `torch.multinomial`. Since the network
        does not enforce a proper row-sum-zero generator, clamp+renormalise
        is what keeps this a well-defined categorical transition at each
        step rather than a softmax-over-logits one-shot jump.
        """
        from torchdiffeq import odeint

        B = history_times.size(0)
        N = self.n_events
        context = self.encode_history(history_times, history_marks, padding_mask)
        device = context.device
        dtype = context.dtype

        x0 = sample_reference(N, horizon=1.0, batch_size=B).to(device).to(dtype)

        def ode_func(s, x):
            s_batch = s.reshape(1, 1).expand(x.size(0), 1).to(x.dtype)
            return self.vector_field(x, s_batch, context)

        ts = torch.linspace(0.0, 1.0, n_steps, device=device, dtype=dtype)
        traj = odeint(ode_func, x0, ts, method="euler")
        predicted_times = traj[-1]  # (B, N)

        dt = 1.0 / n_steps
        k = torch.randint(0, self.n_marks, (B, N), device=device)
        ctx_per_event = (
            context.unsqueeze(1).expand(B, N, self.d_model).reshape(B * N, self.d_model)
        )
        idx = torch.arange(B * N, device=device)
        for step in range(n_steps):
            s_val = step * dt
            k_flat = k.reshape(-1)
            s_flat = torch.full((B * N, 1), s_val, device=device, dtype=dtype)
            R = self.rate_matrix_net(k_flat, s_flat, ctx_per_event)  # (N, K, K)

            # Row of the rate matrix for the current state of each event
            rates = R[idx, k_flat, :]  # (N, K)
            # Off-diagonal: P(k -> j) = R[k, j] * dt
            trans_probs = rates * dt
            # Diagonal (stay): P(k -> k) = 1 + R[k, k] * dt
            diag = R[idx, k_flat, k_flat]  # (N,)
            trans_probs[idx, k_flat] = 1.0 + diag * dt
            # Clamp to a valid categorical and renormalise
            trans_probs = trans_probs.clamp(min=0.0)
            trans_probs = trans_probs / trans_probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)
            k_flat = torch.multinomial(trans_probs, 1).squeeze(-1)
            k = k_flat.reshape(B, N)
        predicted_marks = k

        return predicted_times, predicted_marks


if __name__ == "__main__":
    torch.manual_seed(0)

    n_marks = 22
    n_events = 10
    B = 4
    L = 20

    model = MarkedEventFlow(n_marks=n_marks, n_events=n_events)

    history_times, _ = torch.sort(torch.rand(B, L), dim=-1)
    history_marks = torch.randint(0, n_marks, (B, L))
    target_times, _ = torch.sort(torch.rand(B, n_events), dim=-1)
    target_marks = torch.randint(0, n_marks, (B, n_events))
    padding_mask = torch.ones(B, L, dtype=torch.bool)

    losses = model(
        history_times, history_marks, target_times, target_marks, padding_mask
    )
    print(f"L_time  = {losses['L_time'].item():.4f}")
    print(f"L_mark  = {losses['L_mark'].item():.4f}")
    print(f"L_total = {losses['L_total'].item():.4f}")
    for k_name, v in losses.items():
        assert torch.isfinite(v), f"{k_name} is not finite"

    pred_t, pred_m = model.sample(
        history_times, history_marks, padding_mask, n_steps=20
    )
    print(f"predicted_times shape: {tuple(pred_t.shape)}")
    print(f"predicted_marks shape: {tuple(pred_m.shape)}")
    assert pred_t.shape == (B, n_events)
    assert pred_m.shape == (B, n_events)
    assert torch.isfinite(pred_t).all(), "predicted_times has NaN"
    assert (pred_m >= 0).all() and (pred_m < n_marks).all(), "marks out of range"
    print("All checks passed — losses finite, shapes correct, no NaN.")
