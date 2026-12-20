"""Test-set metrics. Everything here runs on held-out initial conditions only."""

import numpy as np
import torch

from .physics import complete_state, relative_energy_drift


@torch.no_grad()
def predict(model, inputs):
    """Model output (n, n_times, 8) as a NumPy array (float64)."""
    model.eval()
    out = model(torch.as_tensor(inputs, dtype=torch.float32))
    return out.numpy().astype(np.float64)


def position_error(pred, target):
    """Mean absolute error of the 4 position coordinates (x1, y1, x2, y2).

    Shape (n, n_times): one value per trajectory and time. Body 3 is left out
    because it is fully determined by bodies 1 and 2.
    """
    pos = [0, 1, 4, 5]
    return np.abs(pred[..., pos] - target[..., pos]).mean(-1)


def full_mae(pred, target):
    """MAE over all 8 outputs (positions and velocities), the training metric."""
    return np.abs(pred - target).mean(-1)


def energy_drift(pred, energy0):
    """Relative energy drift |E - E0| / |E0|, shape (n, n_times), no softening."""
    return relative_energy_drift(complete_state(pred), energy0[:, None])


def summarise(pred, target, energy0):
    """Scalar numbers for the results table."""
    pos_err = position_error(pred, target)
    drift = energy_drift(pred, energy0)
    return {
        "test_mae_all": float(full_mae(pred, target).mean()),
        "test_mae_pos": float(pos_err.mean()),
        # Drift has a heavy tail (near-collisions), so report the median as well
        # as the mean; the median says what happens to a "typical" trajectory.
        "drift_median": float(np.median(drift)),
        "drift_mean": float(drift.mean()),
    }
