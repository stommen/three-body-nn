"""Data generation with REBOUND, following the setup of Breen et al. (2020).

Initial conditions (all bodies start at rest, which Breen et al. also use):
  body 1 at (1, 0);
  body 2 at a random point (x2, y2) in the left half of the unit disc, x2 <= 0;
  body 3 at -(r1 + r2), so the centre of mass is at the origin.
So a whole trajectory is fixed by just two numbers, (x2, y2). The networks get
(t, x2, y2) and must return the state of bodies 1 and 2 at time t.

Trajectories are integrated with REBOUND's IAS15 integrator, an adaptive
15th-order scheme that keeps energy errors near machine precision
(Rein & Spiegel 2015, MNRAS 446, 1424). Breen et al. used the arbitrary-precision
code Brutus instead; IAS15 is the free, pip-installable stand-in.
"""

from pathlib import Path

import numpy as np

T_END = 5.0  # last time in each trajectory (N-body units)
N_TIMES = 101  # snapshots per trajectory, i.e. dt = 0.05


def time_grid(t_end=T_END, n_times=N_TIMES):
    return np.linspace(0.0, t_end, n_times)


def sample_initial_conditions(n, rng):
    """Uniform samples of (x2, y2) in the half disc {x2 <= 0, x2^2 + y2^2 <= 1}.

    Using r = sqrt(u) makes the points uniform in *area* (not denser near the
    centre), and theta in [pi/2, 3pi/2] keeps x2 <= 0.
    """
    r = np.sqrt(rng.uniform(0.0, 1.0, n))
    theta = rng.uniform(np.pi / 2, 3 * np.pi / 2, n)
    return np.stack([r * np.cos(theta), r * np.sin(theta)], axis=1)


def initial_state(x2, y2):
    """Full state (3, 4) at t = 0 for one initial condition."""
    return np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [x2, y2, 0.0, 0.0],
            [-1.0 - x2, -y2, 0.0, 0.0],
        ]
    )


def simulate(x2, y2, times):
    """Integrate one trajectory and return the states, shape (len(times), 3, 4)."""
    import rebound  # imported here so the rest of the package works without it

    sim = rebound.Simulation()
    sim.G = 1.0
    sim.integrator = "ias15"
    for x, y, vx, vy in initial_state(x2, y2):
        sim.add(m=1.0, x=x, y=y, vx=vx, vy=vy)

    out = np.empty((len(times), 3, 4))
    for k, t in enumerate(times):
        sim.integrate(t, exact_finish_time=1)  # land exactly on the grid time
        for j, p in enumerate(sim.particles):
            out[k, j] = (p.x, p.y, p.vx, p.vy)
    return out


# Data-quality cut: drop a trajectory if the integrator's own relative energy
# error ever exceeds this. Close encounters (two bodies passing at distances
# ~1e-4) are where any fixed-precision integrator struggles; Breen et al. used
# arbitrary-precision Brutus for exactly this reason. Without the cut, about 3%
# of trajectories have energy errors > 1e-3 and some even eject a body
# unphysically, which would teach the networks wrong physics.
MAX_INTEGRATOR_ENERGY_ERROR = 1e-6


def integrator_energy_error(states):
    """Max over time of |E(t) - E(0)| / |E(0)| for true trajectories (n, n_t, 3, 4)."""
    from .physics import total_energy

    energy = total_energy(states)
    return np.max(np.abs(energy - energy[:, :1]) / np.abs(energy[:, :1]), axis=1)


def generate_dataset(n_traj, seed, times=None, max_energy_error=MAX_INTEGRATOR_ENERGY_ERROR):
    """Simulate n_traj random initial conditions, then apply the quality cut.

    Returns a dict of arrays; `n_rejected` records how many were dropped so the
    cut is reported, not hidden.
    """
    times = time_grid() if times is None else times
    rng = np.random.default_rng(seed)
    ics = sample_initial_conditions(n_traj, rng)
    states = np.stack([simulate(x2, y2, times) for x2, y2 in ics])
    keep = integrator_energy_error(states) <= max_energy_error
    return {
        "times": times,
        "ics": ics[keep],
        "states": states[keep],
        "n_rejected": np.array(int((~keep).sum())),
    }


def split_indices(n, seed, frac_val=0.15, frac_test=0.15):
    """Split trajectory indices into train / val / test.

    The split is by *initial condition* (whole trajectories), never by time
    step: a test trajectory is never seen in any form during training.
    """
    perm = np.random.default_rng(seed).permutation(n)
    n_test = int(round(frac_test * n))
    n_val = int(round(frac_val * n))
    return {
        "test": np.sort(perm[:n_test]),
        "val": np.sort(perm[n_test : n_test + n_val]),
        "train": np.sort(perm[n_test + n_val :]),
    }


def save_dataset(data, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **data)


def load_dataset(path):
    """Load a dataset saved by save_dataset (keys: times, ics, states).

    Any other data source (e.g. the original Brutus data) can be used by
    converting it to these three arrays:
      times  (n_times,)               ics (n_traj, 2) = (x2, y2)
      states (n_traj, n_times, 3, 4)  = (x, y, vx, vy) per body
    """
    with np.load(path) as f:
        return {k: f[k] for k in f.files}


def to_model_arrays(data, idx):
    """Arrays the models train on, for the trajectories in idx.

    inputs  (n, n_times, 3): (t / T_end, x2, y2) at every time step
    targets (n, n_times, 8): bodies 1 and 2, (x, y, vx, vy) each
    energy0 (n,):            exact initial energy of each trajectory
    """
    from .physics import total_energy

    times, ics, states = data["times"], data["ics"][idx], data["states"][idx]
    n, n_t = len(idx), len(times)
    inputs = np.empty((n, n_t, 3))
    inputs[..., 0] = times / times[-1]  # scale time to [0, 1]
    inputs[..., 1:] = ics[:, None, :]
    targets = states[:, :, :2, :].reshape(n, n_t, 8)
    energy0 = total_energy(states[:, 0])
    return inputs, targets, energy0
