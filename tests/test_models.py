import torch

from threebody import models, train


def _inputs(batch=4, n_times=11):
    torch.manual_seed(0)
    return torch.rand(batch, n_times, 3)


def test_output_shapes():
    x = _inputs()
    for name in models.MODELS:
        assert models.build_model(name)(x).shape == (4, 11, 8)


def test_mlp_treats_time_points_independently():
    # Shuffling the time points just shuffles the MLP's outputs the same way.
    m, x = models.build_model("mlp"), _inputs()
    perm = torch.randperm(x.shape[1])
    torch.testing.assert_close(m(x)[:, perm], m(x[:, perm]))


def test_lstm_is_causal():
    # Changing a late input must not change earlier outputs of the LSTM.
    m, x = models.build_model("lstm"), _inputs()
    x2 = x.clone()
    x2[:, 8:] += 1.0
    torch.testing.assert_close(m(x)[:, :8], m(x2)[:, :8])


def test_loss_is_finite_and_differentiable():
    m, x = models.build_model("mlp"), _inputs()
    target = torch.randn(4, 11, 8)
    energy0 = -torch.rand(4) - 1.0
    mae, drift = train.loss_terms(m(x), target, energy0)
    (mae + 0.1 * drift).backward()
    assert torch.isfinite(mae) and torch.isfinite(drift)
    assert all(p.grad is not None for p in m.parameters())
