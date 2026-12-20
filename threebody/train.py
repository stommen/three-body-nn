"""Loss function and training loop.

Loss = MAE + alpha * mean relative energy drift

  MAE   = mean |prediction - truth| over all 8 outputs, all times, all trajectories
  drift = |E(prediction) - E0| / |E0|, averaged the same way

E0 is the exact initial energy, known from the initial condition alone. Truth
conserves E to ~1e-10 (IAS15), so the energy term asks the network to do the
same. alpha = 0 is plain supervised learning; larger alpha trades data fit for
physical consistency. This is the "future work" of the TIF285 report.
"""

import copy
import time

import numpy as np
import torch

from .physics import complete_state, relative_energy_drift

# Softening used only in the loss (see physics.total_energy). It is much
# smaller than typical separations (~0.1-1) but stops 1/r from blowing up.
LOSS_SOFTENING = 0.01


def set_seed(seed):
    """Fix every random number generator we use, for reproducible runs."""
    np.random.seed(seed)
    torch.manual_seed(seed)


def loss_terms(pred, target, energy0):
    """Return (mae, energy_drift) as scalar tensors.

    pred, target: (batch, n_times, 8);  energy0: (batch,)
    """
    mae = (pred - target).abs().mean()
    state = complete_state(pred)  # (batch, n_times, 3, 4)
    drift = relative_energy_drift(state, energy0[:, None], softening=LOSS_SOFTENING)
    return mae, drift.mean()


def _to_tensors(*arrays):
    return [torch.as_tensor(a, dtype=torch.float32) for a in arrays]


@torch.no_grad()
def evaluate_loss(model, inputs, targets, energy0, alpha):
    model.eval()
    x, y, e0 = _to_tensors(inputs, targets, energy0)
    mae, drift = loss_terms(model(x), y, e0)
    return {"mae": mae.item(), "drift": drift.item(), "loss": (mae + alpha * drift).item()}


def train(model, train_arrays, val_arrays, alpha, epochs=200, batch_size=32, lr=1e-3, seed=0, log_every=0):
    """Train with Adam + cosine learning-rate decay; keep the best-validation weights.

    train_arrays / val_arrays: (inputs, targets, energy0) from data.to_model_arrays.
    One batch = `batch_size` whole trajectories, so the MLP and the LSTM see the
    same data in every step.
    Returns (best_model, history dict).
    """
    set_seed(seed)
    x, y, e0 = _to_tensors(*train_arrays)
    n = len(x)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    steps_per_epoch = int(np.ceil(n / batch_size))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_per_epoch)
    gen = torch.Generator().manual_seed(seed)  # controls the batch shuffling

    best = {"loss": np.inf}
    history = {"train_loss": [], "val_loss": [], "val_mae": [], "val_drift": []}
    t_start = time.perf_counter()
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(n, generator=gen)
        running = 0.0
        for k in range(steps_per_epoch):
            b = perm[k * batch_size : (k + 1) * batch_size]
            mae, drift = loss_terms(model(x[b]), y[b], e0[b])
            loss = mae + alpha * drift
            opt.zero_grad()
            loss.backward()
            # Clip the gradient norm: the 1/r energy term can give rare huge
            # gradients when a prediction puts two bodies very close together.
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            running += loss.item() * len(b)

        val = evaluate_loss(model, *val_arrays, alpha)
        history["train_loss"].append(running / n)
        history["val_loss"].append(val["loss"])
        history["val_mae"].append(val["mae"])
        history["val_drift"].append(val["drift"])
        if val["loss"] < best["loss"]:  # model selection on validation, never on test
            best = {"loss": val["loss"], "epoch": epoch, "state": copy.deepcopy(model.state_dict())}
        if log_every and (epoch % log_every == 0 or epoch == epochs - 1):
            print(f"  epoch {epoch:4d}  train {running / n:.4f}  val mae {val['mae']:.4f}  val drift {val['drift']:.4f}")

    history["train_seconds"] = time.perf_counter() - t_start
    history["best_epoch"] = best["epoch"]
    model.load_state_dict(best["state"])
    return model, history
