import numpy as np
import pytest

from threebody import data, physics


def test_initial_conditions_lie_in_left_half_disc():
    ics = data.sample_initial_conditions(1000, np.random.default_rng(0))
    assert ics.shape == (1000, 2)
    assert np.all(ics[:, 0] <= 0)
    assert np.all(np.hypot(ics[:, 0], ics[:, 1]) <= 1)


def test_initial_state_has_centre_of_mass_at_origin():
    s = data.initial_state(-0.4, 0.2)
    np.testing.assert_allclose(s.sum(axis=0), 0.0, atol=1e-15)


def test_split_is_disjoint_and_complete():
    split = data.split_indices(100, seed=0)
    all_idx = np.concatenate([split["train"], split["val"], split["test"]])
    assert len(all_idx) == len(set(all_idx)) == 100
    assert len(split["test"]) == 15 and len(split["val"]) == 15


def test_generated_shapes_and_model_arrays():
    pytest.importorskip("rebound")
    times = np.linspace(0, 0.5, 6)
    ds = data.generate_dataset(3, seed=0, times=times)
    n = len(ds["ics"])
    assert ds["states"].shape == (n, 6, 3, 4)

    x, y, e0 = data.to_model_arrays(ds, np.arange(n))
    assert x.shape == (n, 6, 3) and y.shape == (n, 6, 8) and e0.shape == (n,)
    np.testing.assert_allclose(x[:, :, 0], np.broadcast_to(times / times[-1], (n, 6)))
    # Targets rebuilt with complete_state must reproduce the full true state.
    np.testing.assert_allclose(physics.complete_state(y), ds["states"], atol=1e-10)
