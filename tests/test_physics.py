import numpy as np
import pytest
import torch

from threebody import data, physics


def test_energy_of_known_configuration():
    # Bodies at rest on a line at x = 1, -1, 0: pair distances 2, 1, 1.
    # E = -(1/2 + 1/1 + 1/1) = -2.5 in G = m = 1 units.
    state = np.array([[1.0, 0, 0, 0], [-1.0, 0, 0, 0], [0.0, 0, 0, 0]])
    assert physics.total_energy(state) == pytest.approx(-2.5)


def test_kinetic_energy_term():
    # Same positions, body 1 moving with speed 2: kinetic energy 0.5 * 1 * 4 = 2.
    state = np.array([[1.0, 0, 0, 2.0], [-1.0, 0, 0, 0], [0.0, 0, 0, 0]])
    assert physics.total_energy(state) == pytest.approx(-0.5)


def test_numpy_and_torch_energy_agree():
    state = np.random.default_rng(0).normal(size=(5, 7, 3, 4))
    e_np = physics.total_energy(state)
    e_t = physics.total_energy(torch.tensor(state)).numpy()
    np.testing.assert_allclose(e_np, e_t, rtol=1e-12)


def test_complete_state_conserves_com_and_momentum():
    two_body = np.random.default_rng(1).normal(size=(4, 8))
    full = physics.complete_state(two_body)
    assert full.shape == (4, 3, 4)
    np.testing.assert_allclose(full.sum(axis=1), 0.0, atol=1e-12)  # sum of x, y, vx, vy


def test_true_trajectory_conserves_energy():
    pytest.importorskip("rebound")
    states = data.simulate(-0.3, 0.4, np.linspace(0, 1.0, 11))
    drift = physics.relative_energy_drift(states, physics.total_energy(states[0]))
    assert drift.max() < 1e-8


def test_softening_only_matters_at_small_separation():
    state = np.array([[1.0, 0, 0, 0], [-1.0, 0, 0, 0], [0.0, 0, 0, 0]])
    assert physics.total_energy(state, softening=0.01) == pytest.approx(-2.5, rel=1e-3)
