"""Physics helpers: units, state layout and the total energy.

Units: G = 1 and all three masses m = 1 (the same N-body units as Breen et al. 2020).

State layout used everywhere in this repo
-----------------------------------------
A full state is an array of shape (..., 3, 4): three bodies, each with
(x, y, vx, vy). The leading "..." can be anything, e.g. (n_traj, n_time).

The networks only predict bodies 1 and 2 (8 numbers). Body 3 follows exactly
because the setup has its centre of mass at the origin and zero total momentum,
and all masses are equal:  r3 = -(r1 + r2)  and  v3 = -(v1 + v2).
Building this into the model means it can never violate those two conservation
laws, so the only conservation law left to "teach" it is energy.

All functions are written with plain arithmetic so they work on both NumPy
arrays and PyTorch tensors (and stay differentiable for the latter).
"""

G = 1.0
MASS = 1.0


def complete_state(two_body):
    """Rebuild the full 3-body state from bodies 1 and 2.

    two_body: shape (..., 8) ordered (x1, y1, vx1, vy1, x2, y2, vx2, vy2).
    returns:  shape (..., 3, 4).
    """
    b1 = two_body[..., 0:4]
    b2 = two_body[..., 4:8]
    b3 = -(b1 + b2)  # centre of mass and total momentum are both zero
    if hasattr(b1, "unsqueeze"):  # torch tensor
        import torch

        return torch.stack([b1, b2, b3], dim=-2)
    import numpy as np

    return np.stack([b1, b2, b3], axis=-2)


def total_energy(state, softening=0.0):
    """Total energy E = kinetic + potential of a full state (..., 3, 4).

    E = sum_i m v_i^2 / 2  -  sum_{i<j} G m^2 / |r_i - r_j|

    `softening` (eps) replaces |r| by sqrt(|r|^2 + eps^2). Use 0 for evaluation.
    A small eps is only used inside the training loss, so a prediction that puts
    two bodies on top of each other gives a large but finite penalty instead of inf.
    """
    x, y = state[..., 0], state[..., 1]
    vx, vy = state[..., 2], state[..., 3]

    kinetic = 0.5 * MASS * (vx**2 + vy**2).sum(-1)

    potential = 0.0
    for i, j in ((0, 1), (0, 2), (1, 2)):
        r2 = (x[..., i] - x[..., j]) ** 2 + (y[..., i] - y[..., j]) ** 2
        potential = potential - G * MASS * MASS / (r2 + softening**2) ** 0.5
    return kinetic + potential


def relative_energy_drift(state, energy0, softening=0.0):
    """|E(state) - E0| / |E0|, the error measure used for energy conservation.

    energy0 must broadcast against the energy of `state` (shape state.shape[:-2]).
    """
    return abs(total_energy(state, softening) - energy0) / abs(energy0)
