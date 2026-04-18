import torch

from marked_eventflow.model.continuous_flow import (
    VectorFieldNet,
    flow_matching_loss,
    interpolate,
)


def test_vector_field_output_shape():
    B, N, D = 4, 10, 32
    net = VectorFieldNet(n_events=N, d_model=D)
    x = torch.randn(B, N)
    s = torch.rand(B, 1)
    ctx = torch.randn(B, D)
    out = net(x, s, ctx)
    assert out.shape == (B, N)


def test_interpolation_boundaries():
    x0 = torch.randn(4, 8)
    x1 = torch.randn(4, 8)
    assert torch.allclose(interpolate(x0, x1, 0.0), x0)
    assert torch.allclose(interpolate(x0, x1, 1.0), x1)


def test_loss_is_finite():
    B, N, D = 4, 8, 32
    net = VectorFieldNet(n_events=N, d_model=D)
    x0 = torch.randn(B, N)
    x1 = torch.randn(B, N)
    ctx = torch.randn(B, D)
    loss = flow_matching_loss(x0, x1, ctx, net)
    assert loss.dim() == 0
    assert torch.isfinite(loss)


def test_loss_decreases():
    torch.manual_seed(0)
    B, N, D = 4, 8, 32
    net = VectorFieldNet(n_events=N, d_model=D)
    x0 = torch.randn(B, N)
    x1 = torch.randn(B, N)
    ctx = torch.randn(B, D)
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)

    def avg_loss(n: int = 32) -> float:
        with torch.no_grad():
            total = 0.0
            for _ in range(n):
                total += flow_matching_loss(x0, x1, ctx, net).item()
            return total / n

    initial = avg_loss()
    for _ in range(10):
        opt.zero_grad()
        loss = flow_matching_loss(x0, x1, ctx, net)
        loss.backward()
        opt.step()
    final = avg_loss()
    assert final < initial, f"loss did not decrease: {initial:.4f} -> {final:.4f}"
