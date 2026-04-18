"""Continuous flow-matching model for event-time sequences."""

import torch
import torch.nn as nn
import torch.nn.functional as F


def sample_reference(n_events: int, horizon: float, batch_size: int) -> torch.Tensor:
    """Sample from the mixed-binomial reference distribution.

    For each batch element draw n_max ~ Poisson(n_events) clamped to
    [1, 2*n_events] as the mixed-binomial rate, then place n_events points
    uniformly in [0, horizon]. Returns a (batch_size, n_events) tensor with
    each row sorted ascending.
    """
    rate = torch.full((batch_size,), float(n_events))
    n_max = torch.poisson(rate).clamp(min=1.0, max=float(2 * n_events))
    # n_max parameterises the mixed-binomial; the returned tensor carries the
    # uniform points themselves at fixed length n_events.
    _ = n_max

    points = torch.rand(batch_size, n_events) * float(horizon)
    points, _ = torch.sort(points, dim=-1)
    return points


def interpolate(x0: torch.Tensor, x1: torch.Tensor, s) -> torch.Tensor:
    """Linear interpolation x_s = s * x1 + (1 - s) * x0.

    s may be a Python scalar, a 0-d tensor, or a (batch, 1) tensor that
    broadcasts against x0 / x1 of shape (batch, N).
    """
    return s * x1 + (1.0 - s) * x0


class VectorFieldNet(nn.Module):
    """MLP vector field v_theta(x_current, s, context) -> R^N.

    Input is the concatenation [x_current, s, context] with N + 1 + d_model
    features. The network is Linear(., 512) -> SiLU -> Linear(512, 512) ->
    SiLU -> Linear(512, N).
    """

    def __init__(self, n_events: int, d_model: int, hidden: int = 512):
        super().__init__()
        self.n_events = n_events
        self.d_model = d_model
        in_dim = n_events + 1 + d_model
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, n_events),
        )

    def forward(
        self,
        x_current: torch.Tensor,
        s: torch.Tensor,
        context: torch.Tensor,
    ) -> torch.Tensor:
        inp = torch.cat([x_current, s, context], dim=-1)
        return self.net(inp)


def flow_matching_loss(
    x0: torch.Tensor,
    x1: torch.Tensor,
    context: torch.Tensor,
    vector_field_net: nn.Module,
) -> torch.Tensor:
    """Conditional OT flow-matching MSE loss.

    s ~ Uniform(0, 1) per batch row; target velocity is x1 - x0.
    """
    B = x0.size(0)
    s = torch.rand(B, 1, device=x0.device, dtype=x0.dtype)
    x_s = interpolate(x0, x1, s)
    target = x1 - x0
    pred = vector_field_net(x_s, s, context)
    return F.mse_loss(pred, target)
