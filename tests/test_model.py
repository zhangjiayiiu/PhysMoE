import torch

from physmoe.model import PhysMoE, PhysMoEConfig, PhysMoELoss


def test_model_shapes_and_probabilities():
    config = PhysMoEConfig(seq_len=24, pred_len=4, num_features=5, d_model=16, router_hidden=8)
    model = PhysMoE(config)
    x = torch.randn(3, 24, 5)
    y, aux = model(x, return_aux=True)
    assert y.shape == (3, 4)
    assert aux["routing_weights"].shape == (3, 24, 2)
    assert aux["sse_attention"].shape == (3, 24, 24)
    assert aux["weather_self_attention"].shape == (3, 24, 24)
    assert aux["weather_power_cross_attention"].shape == (3, 24, 24)
    torch.testing.assert_close(aux["routing_weights"].sum(dim=-1), torch.ones(3, 24))


def test_loss_is_finite():
    loss_fn = PhysMoELoss(1e-3, 1e-3)
    y_hat = torch.rand(2, 4)
    y_true = torch.rand(2, 4)
    cmax = torch.ones(2, 4)
    night = torch.zeros(2, 4)
    loss, parts = loss_fn(y_hat, y_true, cmax, night)
    assert torch.isfinite(loss)
    assert set(parts) == {"mse", "capacity", "night"}
