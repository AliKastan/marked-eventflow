"""Loss helpers for marked event flow training."""

from typing import Dict

import torch
import torch.nn.functional as F


class LossTracker:
    """Accumulate L_time / L_mark / L_total and report their running means."""

    KEYS = ("L_time", "L_mark", "L_total")

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.totals = {k: 0.0 for k in self.KEYS}
        self.count = 0

    def update(self, loss_dict: Dict[str, torch.Tensor]) -> None:
        for k in self.KEYS:
            if k in loss_dict:
                v = loss_dict[k]
                v = v.item() if torch.is_tensor(v) else float(v)
                self.totals[k] += v
        self.count += 1

    def summary(self) -> Dict[str, float]:
        if self.count == 0:
            return {k: 0.0 for k in self.KEYS}
        return {k: self.totals[k] / self.count for k in self.KEYS}


def get_lambda_schedule(
    epoch: int,
    warmup_epochs: int = 15,
    lambda_final: float = 1.0,
) -> float:
    """Linearly ramp lambda_mark from 0 -> lambda_final across warmup_epochs.

    Prevents the mark cross-entropy from dominating early training while the
    time flow is still noisy.
    """
    if warmup_epochs <= 0 or epoch >= warmup_epochs:
        return float(lambda_final)
    return float(lambda_final) * (float(epoch) / float(warmup_epochs))


# ---------------------------------------------------------------------------
# Legacy single-next-event losses kept for test_discrete_flow.py.
# ---------------------------------------------------------------------------

def flow_matching_loss(
    model_v,
    x1: torch.Tensor,
    context: torch.Tensor,
) -> torch.Tensor:
    """Conditional OT flow-matching MSE for a (B, 1) target."""
    B = x1.size(0)
    x0 = torch.randn_like(x1)
    t = torch.rand(B, 1, device=x1.device)
    x_t = (1.0 - t) * x0 + t * x1
    target = x1 - x0
    pred = model_v(x_t, t, context)
    return F.mse_loss(pred, target)


def discrete_flow_loss(
    model_p,
    marks: torch.Tensor,
    context: torch.Tensor,
    num_marks: int,
) -> torch.Tensor:
    """Mask-and-denoise cross-entropy loss for a (B,) mark target."""
    B = marks.size(0)
    t = torch.rand(B, 1, device=marks.device)
    mask_prob = 1.0 - t.squeeze(-1)
    mask = torch.rand(B, device=marks.device) < mask_prob
    x_in = marks.clone()
    x_in[mask] = num_marks  # MASK id
    logits = model_p(x_in, t, context)
    return F.cross_entropy(logits, marks)
