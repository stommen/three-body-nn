"""Evaluate every trained run on the held-out test set; write the table and figures.

python scripts/evaluate_and_plot.py

Outputs (in results/):
  results_table.md / results_table.csv   model x alpha -> test metrics, training time
  summary.json                           the headline numbers quoted in the README
  fig_error_vs_horizon.png               position error against prediction time
  fig_energy_drift.png                   energy drift against time, one line per alpha
  fig_alpha_tradeoff.png                 test MAE against energy drift for each alpha
  fig_sensitivity.png                    divergence of perturbed trajectories, true vs predicted

Choosing alpha uses the *validation* split only (rule fixed before looking at test):
  best alpha = the alpha with the lowest validation energy drift among those
               whose validation MAE is within 5 % of the alpha = 0 run.
The test set is used once, to report the numbers of models chosen this way.
"""

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from run_sweep import ALPHAS, MODEL_NAMES, SEEDS, SPLIT_SEED, run_name  # noqa: E402
from threebody import data, evaluate, models, physics  # noqa: E402

RUNS = ROOT / "results/runs"
OUT = ROOT / "results"
MAE_TOLERANCE = 1.05  # the "within 5 %" in the alpha-selection rule
N_SENSITIVITY = 100  # test trajectories used in the perturbation experiment
PERTURBATION = 1e-3  # size of the nudge to (x2, y2)
LABEL = {"mlp": "Dense MLP", "lstm": "LSTM"}

torch.manual_seed(0)
ds = data.load_dataset(ROOT / "data/threebody.npz")
split = data.split_indices(len(ds["ics"]), SPLIT_SEED)
x_test, y_test, e0_test = data.to_model_arrays(ds, split["test"])
times = ds["times"]


def load(model_name, alpha, seed):
    folder = RUNS / run_name(model_name, alpha, seed)
    m = models.build_model(model_name)
    m.load_state_dict(torch.load(folder / "model.pt"))
    hist = json.loads((folder / "history.json").read_text())
    return m, hist


# ---------------------------------------------------------------- evaluate all runs
rows, curves, preds = [], {}, {}
for name in MODEL_NAMES:
    for alpha in ALPHAS:
        per_seed = []
        for seed in SEEDS:
            m, hist = load(name, alpha, seed)
            pred = evaluate.predict(m, x_test)
            preds[(name, alpha, seed)] = pred
            s = evaluate.summarise(pred, y_test, e0_test)
            s["val_mae"] = hist["val_mae"][hist["best_epoch"]]
            s["val_drift"] = hist["val_drift"][hist["best_epoch"]]
            s["train_minutes"] = hist["train_seconds"] / 60
            s["n_parameters"] = hist["n_parameters"]
            per_seed.append(s)
        curves[(name, alpha)] = {
            "pos_err": np.mean([evaluate.position_error(preds[(name, alpha, sd)], y_test).mean(0) for sd in SEEDS], 0),
            "drift": np.mean([np.median(evaluate.energy_drift(preds[(name, alpha, sd)], e0_test), 0) for sd in SEEDS], 0),
        }
        row = {"model": name, "alpha": alpha}
        for k in per_seed[0]:
            vals = np.array([s[k] for s in per_seed])
            row[k] = vals.mean()
            row[k + "_spread"] = (vals.max() - vals.min()) / 2  # half the range over seeds
        rows.append(row)

# ---------------------------------------------------------------- alpha selection (validation only)
best_alpha = {}
for name in MODEL_NAMES:
    r = [row for row in rows if row["model"] == name]
    ref = next(row for row in r if row["alpha"] == 0.0)["val_mae"]
    ok = [row for row in r if row["val_mae"] <= MAE_TOLERANCE * ref]
    best_alpha[name] = min(ok, key=lambda row: row["val_drift"])["alpha"]
best_model = min(rows, key=lambda row: row["val_mae"])  # lowest validation MAE overall

# ---------------------------------------------------------------- table
OUT.mkdir(exist_ok=True)
cols = ["model", "alpha", "test_mae_all", "test_mae_pos", "drift_median", "drift_mean", "val_mae", "val_drift",
        "train_minutes"]
with open(OUT / "results_table.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols + [c + "_spread" for c in cols[2:]])
    w.writeheader()
    for row in rows:
        w.writerow({k: row[k] for k in w.fieldnames})

lines = [
    "| Model | α | Test MAE (all 8 outputs) | Test MAE (positions) | Energy drift, median | Energy drift, mean | Train time (min) |",
    "|---|---|---|---|---|---|---|",
]
for row in rows:
    mark = " ★" if row["alpha"] == best_alpha[row["model"]] else ""
    lines.append(
        f"| {LABEL[row['model']]} | {row['alpha']:g}{mark} | {row['test_mae_all']:.3f} ± {row['test_mae_all_spread']:.3f} "
        f"| {row['test_mae_pos']:.3f} ± {row['test_mae_pos_spread']:.3f} "
        f"| {row['drift_median']:.3f} ± {row['drift_median_spread']:.3f} "
        f"| {row['drift_mean']:.2f} ± {row['drift_mean_spread']:.2f} | {row['train_minutes']:.1f} |"
    )
(OUT / "results_table.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))

# ---------------------------------------------------------------- figure: error vs horizon
fig, ax = plt.subplots(figsize=(6, 4))
colors = {"mlp": "C0", "lstm": "C1"}
for name in MODEL_NAMES:
    ax.plot(times, curves[(name, 0.0)]["pos_err"], color=colors[name], label=f"{LABEL[name]}, α = 0")
    a = best_alpha[name]
    if a != 0.0:
        ax.plot(times, curves[(name, a)]["pos_err"], color=colors[name], ls="--", label=f"{LABEL[name]}, α = {a:g}")
ax.set(xlabel="time t (N-body units)", ylabel="position MAE on test set", yscale="log",
       title="Prediction error against horizon (held-out initial conditions)")
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "fig_error_vs_horizon.png", dpi=150)

# ---------------------------------------------------------------- figure: energy drift vs time
fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
cmap = plt.get_cmap("viridis")
for ax, name in zip(axes, MODEL_NAMES):
    for i, alpha in enumerate(ALPHAS):
        ax.plot(times, curves[(name, alpha)]["drift"], color=cmap(i / (len(ALPHAS) - 1)), label=f"α = {alpha:g}")
    ax.set(title=LABEL[name], xlabel="time t", yscale="log")
axes[0].set_ylabel("median |E − E₀| / |E₀| on test set")
axes[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "fig_energy_drift.png", dpi=150)

# ---------------------------------------------------------------- figure: alpha trade-off
fig, ax = plt.subplots(figsize=(6, 4))
for name in MODEL_NAMES:
    r = [row for row in rows if row["model"] == name]
    ax.errorbar([row["drift_median"] for row in r], [row["test_mae_all"] for row in r],
                xerr=[row["drift_median_spread"] for row in r], yerr=[row["test_mae_all_spread"] for row in r],
                marker="o", color=colors[name], label=LABEL[name])
    for row in r:
        ax.annotate(f"{row['alpha']:g}", (row["drift_median"], row["test_mae_all"]), fontsize=8,
                    textcoords="offset points", xytext=(4, 4))
ax.set(xscale="log", xlabel="median energy drift (test)", ylabel="test MAE (all outputs)",
       title="α trade-off: data fit vs energy conservation")
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "fig_alpha_tradeoff.png", dpi=150)

# ---------------------------------------------------------------- sensitivity to initial conditions
# Nudge (x2, y2) of N test trajectories by PERTURBATION in a random direction.
# True divergence: integrate both with REBOUND. Model divergence: predict both.
# A chaotic system amplifies the nudge exponentially; a smooth network cannot.
rng = np.random.default_rng(0)
idx = split["test"][:N_SENSITIVITY]
ics = ds["ics"][idx]
angle = rng.uniform(0, 2 * np.pi, len(idx))
ics_p = ics + PERTURBATION * np.stack([np.cos(angle), np.sin(angle)], 1)
true_p = np.stack([data.simulate(a, b, times) for a, b in ics_p])
true = ds["states"][idx]
true_div = np.abs(true[:, :, :2, :2] - true_p[:, :, :2, :2]).mean((-1, -2))  # same MAE-style norm

x_p = x_test[:N_SENSITIVITY].copy()
x_p[..., 1:] = ics_p[:, None, :]
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(times, np.median(true_div, 0), "k", lw=2, label=f"true (REBOUND), δ = {PERTURBATION:g}")
sens = {"true_median_divergence_at_T": float(np.median(true_div, 0)[-1])}
for name in MODEL_NAMES:
    a = best_alpha[name]
    m, _ = load(name, a, SEEDS[0])
    p0 = evaluate.predict(m, x_test[:N_SENSITIVITY])
    p1 = evaluate.predict(m, x_p)
    div = np.abs(p0[..., [0, 1, 4, 5]] - p1[..., [0, 1, 4, 5]]).mean(-1)
    err = evaluate.position_error(p0, y_test[:N_SENSITIVITY])
    ax.plot(times, np.median(div, 0), color=colors[name], label=f"{LABEL[name]} (α = {a:g}), same δ")
    ax.plot(times, np.median(err, 0), color=colors[name], ls=":", label=f"{LABEL[name]} error vs truth")
    sens[f"{name}_median_divergence_at_T"] = float(np.median(div, 0)[-1])
ax.set(yscale="log", xlabel="time t", ylabel="median position difference",
       title="Sensitivity to a small change of initial condition")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "fig_sensitivity.png", dpi=150)

# ---------------------------------------------------------------- headline numbers
def at_time(curve, t):
    return float(np.interp(t, times, curve))


summary = {
    "n_trajectories": {k: int(len(v)) for k, v in split.items()},
    "n_rejected_by_quality_cut": int(ds["n_rejected"]),
    "best_alpha": best_alpha,
    "best_model_by_val_mae": {"model": best_model["model"], "alpha": best_model["alpha"],
                              "test_mae_all": best_model["test_mae_all"], "test_mae_pos": best_model["test_mae_pos"]},
    "position_error_vs_time": {
        f"{n}_a{a:g}": {f"t={t:g}": at_time(curves[(n, a)]["pos_err"], t) for t in (0.5, 1, 2, 3, 4, 5)}
        for n in MODEL_NAMES for a in sorted({0.0, best_alpha[n]})
    },
    "sensitivity": sens,
}
(OUT / "summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
