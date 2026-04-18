"""Discrete flow-matching components for event marks."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiscreteFlow(nn.Module):
    """Legacy mask-and-denoise discrete flow for single-step mark prediction."""

    MASK_ID = -1

    def __init__(self, num_marks: int, context_dim: int, hidden: int = 128):
        super().__init__()
        self.num_marks = num_marks
        self.mark_emb = nn.Embedding(num_marks + 1, hidden)
        self.t_proj = nn.Linear(1, hidden)
        self.ctx_proj = nn.Linear(context_dim, hidden)
        self.net = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, num_marks),
        )

    def forward(self, x: torch.Tensor, t: torch.Tensor, context: torch.Tensor):
        h = self.mark_emb(x) + self.t_proj(t) + self.ctx_proj(context)
        return self.net(h)

    @torch.no_grad()
    def sample(self, context: torch.Tensor, n_steps: int = 20):
        B = context.size(0)
        x = torch.full((B,), self.num_marks, dtype=torch.long, device=context.device)
        for step in range(n_steps):
            t = torch.full((B, 1), step / n_steps, device=context.device)
            logits = self.forward(x, t, context)
            probs = F.softmax(logits, dim=-1)
            x = torch.multinomial(probs, num_samples=1).squeeze(-1)
        return x


class RateMatrixNet(nn.Module):
    """Neural rate-matrix network for CTMC-based discrete flow.

    Given a current state k, time s, and context, returns a (K, K) matrix
    whose row-softmax is used as the transition distribution from state k.
    """

    def __init__(self, n_marks: int, d_model: int, hidden: int = 256):
        super().__init__()
        self.n_marks = n_marks
        self.K = n_marks
        self.mark_emb = nn.Embedding(n_marks, hidden)
        self.s_proj = nn.Linear(1, hidden)
        self.ctx_proj = nn.Linear(d_model, hidden)
        self.net = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, n_marks * n_marks),
        )

    def forward(self, k: torch.Tensor, s: torch.Tensor, context: torch.Tensor):
        """k: (B,) long,  s: (B, 1) float,  context: (B, D) float  ->  (B, K, K)."""
        h = self.mark_emb(k) + self.s_proj(s) + self.ctx_proj(context)
        out = self.net(h)
        return out.view(-1, self.K, self.K)


def discrete_flow_loss(
    target_marks: torch.Tensor,
    s: torch.Tensor,
    context: torch.Tensor,
    rate_matrix_net: nn.Module,
    n_marks: int,
) -> torch.Tensor:
    """Cross-entropy loss for CTMC discrete flow matching.

    Args:
        target_marks: (B, N) long in [0, K).
        s:            (B, 1) float in [0, 1]. A single s shared across N.
        context:      (B, D) float.
        rate_matrix_net: forward (k, s, ctx) -> (B, K, K).
        n_marks:      K.

    For each of N per-batch targets, corrupt with probability (1 - s), run the
    rate-matrix net at the corrupted state, and take the softmax row pointed
    at by the current state as a categorical over the next state. CE against
    the true target.
    """
    B, N = target_marks.shape
    D = context.shape[-1]
    device = target_marks.device

    noise_marks = torch.randint(0, n_marks, (B, N), device=device)
    s_full = s.expand(B, N)
    u = torch.rand(B, N, device=device)
    use_target = u < s_full
    x_s = torch.where(use_target, target_marks, noise_marks)  # (B, N)

    x_s_flat = x_s.reshape(-1)
    s_flat = s_full.reshape(-1, 1)
    ctx_flat = context.unsqueeze(1).expand(B, N, D).reshape(-1, D)

    R = rate_matrix_net(x_s_flat, s_flat, ctx_flat)  # (B*N, K, K)
    idx = torch.arange(B * N, device=device)
    logits = R[idx, x_s_flat, :]  # (B*N, K)
    target_flat = target_marks.reshape(-1)
    return F.cross_entropy(logits, target_flat)
