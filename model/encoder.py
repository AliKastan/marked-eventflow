"""Hawkes-augmented Transformer encoder for marked temporal point processes."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def get_sinusoidal_embedding(times: torch.Tensor, dim: int = 64) -> torch.Tensor:
    """Sinusoidal embedding of continuous-valued times.

    Args:
        times: any shape (..., ). Typically (B, L).
        dim: embedding dimension, must be even.

    Returns:
        Tensor of shape (..., dim).
    """
    assert dim % 2 == 0, "dim must be even"
    device = times.device
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0)
        * torch.arange(half, device=device, dtype=torch.float32)
        / float(half)
    )  # (half,)
    args = times.unsqueeze(-1).float() * freqs  # (..., half)
    return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)  # (..., dim)


class HawkesInfluence(nn.Module):
    """Learnable pairwise Hawkes excitation / decay parameters.

    Intensity contribution from a past event of type j at time t to type i at
    query_time q is:
        phi_ij * exp(-delta_ij * (q - t))

    phi and delta are stored as raw parameters and passed through softplus so
    they stay positive.
    """

    def __init__(self, K: int):
        super().__init__()
        self.K = K
        self.phi = nn.Parameter(torch.full((K, K), 0.5))
        self.delta = nn.Parameter(torch.full((K, K), 1.0))

    def compute_influence(
        self,
        history_times: torch.Tensor,
        history_marks: torch.Tensor,
        query_time: torch.Tensor,
    ) -> torch.Tensor:
        """Compute the (K, K) influence matrix at query_time given history."""
        phi = F.softplus(self.phi)       # (K, K)
        delta = F.softplus(self.delta)   # (K, K)
        K = self.K
        device = phi.device
        dtype = phi.dtype

        if history_times.numel() == 0:
            return torch.zeros(K, K, device=device, dtype=dtype)

        dt = query_time - history_times  # (N,)
        past = dt > 0
        if not bool(past.any()):
            return torch.zeros(K, K, device=device, dtype=dtype)
        dt = dt[past]                            # (N',)
        marks = history_marks[past].long()       # (N',)

        decay = torch.exp(-delta.unsqueeze(0) * dt.view(-1, 1, 1))  # (N', K, K)
        mark_oh = F.one_hot(marks, num_classes=K).to(decay.dtype)   # (N', K)
        H = torch.einsum("nij,nj->ij", decay, mark_oh)
        return phi * H

    def compute_influence_batch(
        self,
        times: torch.Tensor,
        marks: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Return (B, L, K, K) — influence at each position using strictly prior valid events.

        Vectorised via cumulative sums:
            H[b, l, i, j] = phi[i, j] * exp(-delta[i, j] * t[b, l])
                            * sum_{k<l, valid, mark[b,k]=j} exp(delta[i, j] * t[b, k])
        """
        B, L = times.shape
        K = self.K
        dtype = times.dtype
        phi = F.softplus(self.phi)      # (K, K)
        delta = F.softplus(self.delta)  # (K, K)

        mark_oh = F.one_hot(marks.clamp(min=0).long(), num_classes=K).to(dtype)  # (B, L, K)
        mark_oh = mark_oh * mask.to(dtype).unsqueeze(-1)                         # zero padded rows

        # exp(delta_ij * t[b,k]) * 1[mark[b,k] == j], shape (B, L, K, K)
        exp_pos = torch.exp(delta.view(1, 1, K, K) * times.view(B, L, 1, 1))
        exp_term = exp_pos * mark_oh.unsqueeze(2)  # broadcast over the i axis

        cumsum = torch.cumsum(exp_term, dim=1)                    # (B, L, K, K)
        prior = torch.zeros_like(cumsum)
        prior[:, 1:] = cumsum[:, :-1]                             # strictly prior

        decay_l = torch.exp(-delta.view(1, 1, K, K) * times.view(B, L, 1, 1))  # (B, L, K, K)
        H = phi.view(1, 1, K, K) * decay_l * prior
        return H


class TransformerEncoder(nn.Module):
    """Transformer encoder over events with sinusoidal time, learned mark
    embedding, and externally-provided flattened Hawkes-influence features.
    """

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
        hawkes_dim: int = 128,
    ):
        super().__init__()
        self.K = K
        self.d_model = d_model
        self.time_dim = time_dim
        self.mark_dim = mark_dim

        self.mark_emb = nn.Embedding(K, mark_dim)
        self.hawkes_proj = nn.Linear(K * K, hawkes_dim)
        self.input_proj = nn.Linear(time_dim + mark_dim + hawkes_dim, d_model)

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
        hawkes_influence: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Args:
            times: (B, L) float
            marks: (B, L) long in [0, K)
            hawkes_influence: (B, L, K, K) float
            mask:  (B, L) bool, True for valid positions

        Returns:
            context: (B, d_model) mean-pooled over valid positions.
        """
        B, L = times.shape

        time_emb = get_sinusoidal_embedding(times, self.time_dim)            # (B, L, 64)
        mark_emb = self.mark_emb(marks.clamp(min=0))                         # (B, L, 64)
        hawkes_feat = self.hawkes_proj(hawkes_influence.view(B, L, -1))      # (B, L, 128)

        x = torch.cat([time_emb, mark_emb, hawkes_feat], dim=-1)             # (B, L, 256)
        x = self.input_proj(x)                                               # (B, L, d_model)

        key_padding_mask = ~mask
        out = self.transformer(x, src_key_padding_mask=key_padding_mask)

        mask_f = mask.to(out.dtype).unsqueeze(-1)
        pooled = (out * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
        return pooled
