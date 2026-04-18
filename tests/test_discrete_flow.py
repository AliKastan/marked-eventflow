import torch

from marked_eventflow.model.discrete_flow import DiscreteFlow
from marked_eventflow.training.losses import discrete_flow_loss


def test_discrete_flow_forward_shape():
    B, C, K = 4, 16, 22
    flow = DiscreteFlow(num_marks=K, context_dim=C, hidden=32)
    x = torch.randint(0, K, (B,))
    t = torch.rand(B, 1)
    ctx = torch.randn(B, C)
    logits = flow(x, t, ctx)
    assert logits.shape == (B, K)


def test_discrete_flow_loss_is_scalar():
    B, C, K = 4, 16, 22
    flow = DiscreteFlow(num_marks=K, context_dim=C, hidden=32)
    marks = torch.randint(0, K, (B,))
    ctx = torch.randn(B, C)
    loss = discrete_flow_loss(flow, marks, ctx, num_marks=K)
    assert loss.dim() == 0
    assert torch.isfinite(loss)


def test_discrete_flow_sample_range():
    B, C, K = 3, 16, 22
    flow = DiscreteFlow(num_marks=K, context_dim=C, hidden=32)
    ctx = torch.randn(B, C)
    x = flow.sample(ctx, n_steps=3)
    assert x.shape == (B,)
    assert x.min() >= 0 and x.max() < K
