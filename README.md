# Neural networks for the chaotic three-body problem (PyTorch)

![tests](https://github.com/stommen/three-body-nn/actions/workflows/tests.yml/badge.svg)

**Summary.** Can a neural network replace a numerical integrator for the
chaotic three-body problem, and does adding a physics term to the loss help?
Following Breen et al. (2020), I simulate 4000 planar, equal-mass three-body
trajectories with REBOUND, train a dense MLP and an LSTM in PyTorch to map
(time, initial condition) to the full state, and add an energy-conservation
penalty, MAE + α · energy drift, sweeping α over six values with two seeds each.
Everything is evaluated on 550 held-out initial conditions never seen in
training. The best model (LSTM, α = 0) reaches a test position MAE of
**0.137** (N-body length units, over t ∈ [0, 5]). The error stays below 0.03
up to t = 1, then grows 30–40× from t = 0.5 to t = 5 (to 0.35–0.41), with the
biggest jump at the first close encounter. The energy term buys a lot of physics for little accuracy: at the
α chosen on validation (α = 0.03) the median energy drift falls **3.4×** for
the MLP (0.31 → 0.09) and **2.7×** for the LSTM (0.18 → 0.07), at a cost of
+2 % and +4 % in test MAE. A perturbation test shows that the remaining error is
mainly model error rather than the chaos limit, and that the networks are about
10× less sensitive to their initial conditions than the true dynamics.

This extends a course project in TIF285 (Learning from data, Chalmers,
October 2024), done by Jonatan Haraldsson and Oscar Stommendal in Keras
([report](https://stommen.github.io/reports/project_2_tif285/)). That project
trained dense, Conv1D and LSTM networks on the Brutus data of Breen et al.,
found a 10-layer dense network (Dense_10) best, and added an energy term to the
MAE loss with α = 0.01. The energy term improved energy conservation but made
trajectories visually less similar to Brutus, and the report suggested tuning α
as future work. This repository is a fresh re-implementation in PyTorch that
does that, with new data and a held-out evaluation.

### What is new compared with the TIF285 project

| | TIF285 (2024) | This repository |
|---|---|---|
| Framework | Keras | PyTorch |
| Data | Brutus data from Breen et al. (7623 trajectories after cleaning) | Own REBOUND/IAS15 simulations (3670 after a quality cut), regenerable from a script |
| Split | 90 % train / 10 % validation | 70 / 15 / 15 train / validation / **held-out test** by initial condition |
| Evaluation | Mainly visual comparison of trajectories, one-trajectory energy plot | Test MAE, error vs horizon, energy drift vs time, perturbation test, all over 550 test trajectories |
| Energy term α | α = 0.01, chosen by trying a few values | Sweep over 6 values × 2 seeds, α chosen on validation by a fixed rule |
| Body 3 | From the centre-of-mass condition | Same, plus zero total momentum for its velocity |
| Recurrent model | LSTM models did worse than Dense_10 | LSTM did better than the dense MLP (see Results) |

## Results

Test set: 550 held-out trajectories, 101 time points each on t ∈ [0, 5].
Values are the mean over 2 seeds ± half their range. Energy drift is
|E − E₀| / |E₀| averaged over all test points. ★ = α chosen on the validation
set (lowest validation drift with at most 5 % higher validation MAE than α = 0).

| Model | α | Test MAE (all 8 outputs) | Test MAE (positions) | Energy drift, median | Energy drift, mean | Train time (min) |
|---|---|---|---|---|---|---|
| Dense MLP | 0 | 0.296 ± 0.003 | 0.179 ± 0.004 | 0.308 ± 0.014 | 1.04 ± 0.07 | 9.4 |
| Dense MLP | 0.01 | 0.295 ± 0.004 | 0.173 ± 0.002 | 0.156 ± 0.001 | 0.37 ± 0.02 | 9.5 |
| Dense MLP | 0.03 ★ | 0.302 ± 0.001 | 0.185 ± 0.001 | 0.091 ± 0.000 | 0.19 ± 0.00 | 9.8 |
| Dense MLP | 0.1 | 0.332 ± 0.002 | 0.198 ± 0.001 | 0.036 ± 0.001 | 0.07 ± 0.00 | 9.9 |
| Dense MLP | 0.3 | 0.392 ± 0.016 | 0.259 ± 0.017 | 0.011 ± 0.001 | 0.02 ± 0.00 | 9.4 |
| Dense MLP | 1 | 0.575 ± 0.016 | 0.519 ± 0.024 | 0.001 ± 0.000 | 0.00 ± 0.00 | 9.0 |
| LSTM | 0 | 0.251 ± 0.003 | 0.137 ± 0.002 | 0.181 ± 0.002 | 0.72 ± 0.02 | 10.7 |
| LSTM | 0.01 | 0.255 ± 0.000 | 0.143 ± 0.000 | 0.113 ± 0.004 | 0.35 ± 0.00 | 11.2 |
| LSTM | 0.03 ★ | 0.261 ± 0.000 | 0.153 ± 0.001 | 0.068 ± 0.002 | 0.19 ± 0.00 | 11.3 |
| LSTM | 0.1 | 0.273 ± 0.002 | 0.166 ± 0.002 | 0.030 ± 0.000 | 0.07 ± 0.00 | 11.5 |
| LSTM | 0.3 | 0.294 ± 0.004 | 0.190 ± 0.002 | 0.013 ± 0.001 | 0.03 ± 0.00 | 11.9 |
| LSTM | 1 | 0.330 ± 0.004 | 0.221 ± 0.001 | 0.005 ± 0.000 | 0.01 ± 0.00 | 11.8 |

Training: 150 epochs on one CPU thread per run (4-core cloud VM). MLP 150 k
parameters, LSTM 201 k.

**Error against prediction horizon.** Position MAE is 0.01–0.03 up to t = 1, jumps
by ~10× between t = 1 and 1.5, then grows steadily (MLP 0.15 → 0.41, LSTM
0.10 → 0.35 from t = 2 to 5). 94 % of test trajectories have a close encounter
(separation < 0.1), with the first one at median t ≈ 1.15. The LSTM's spike at
t = 0 is a "cold start": it begins from an empty memory.

![error vs horizon](results/fig_error_vs_horizon.png)

**Energy drift against time, for each α.**

![energy drift](results/fig_energy_drift.png)

**The α trade-off.**

![alpha trade-off](results/fig_alpha_tradeoff.png)

**Chaos vs model error.** 100 test initial conditions nudged by 10⁻³. True
trajectories (black) diverge ~100× by t = 5; the networks' outputs (solid)
diverge only ~10× as much as that. Their actual errors (dotted) sit roughly
8–20× above the chaotic divergence, so most of the error is model error.

![sensitivity](results/fig_sensitivity.png)

## How to run

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or a normal torch install
pip install -r requirements.txt
python -m pytest                      # 14 unit tests, a few seconds

./reproduce.sh                        # everything below in one go (~1.5 h on 4 CPU cores)
python scripts/generate_data.py       # data/threebody.npz, ~45 s
python scripts/run_sweep.py           # 24 training runs -> results/runs/
python scripts/evaluate_and_plot.py   # table, figures, results/summary.json
```

All randomness is seeded (data seed 2026, split seed 0, training seeds 0 and 1).
The dataset is not committed; `generate_data.py` recreates it.

## Repository layout

```
threebody/physics.py    energy, state layout, body 3 from conservation laws
threebody/data.py       initial conditions, REBOUND simulation, quality cut, split
threebody/models.py     DenseMLP (10 x 128) and LSTMNet (2 x 128)
threebody/train.py      loss = MAE + alpha * energy drift, training loop
threebody/evaluate.py   test metrics
scripts/                data generation, sweep, evaluation + figures
tests/                  unit tests (energy, shapes, splits, causality)
WALKTHROUGH.md          every design choice explained
```

## Method in brief

See [WALKTHROUGH.md](WALKTHROUGH.md) for the reasoning behind each choice.

- **Data:** bodies start at rest at (1, 0), (x₂, y₂) and −(r₁ + r₂), with
  (x₂, y₂) uniform in the left unit half-disc, as in Breen et al. G = m = 1.
  Integrated with REBOUND/IAS15 to t = 5. Trajectories whose integrator energy
  error exceeds 10⁻⁶ are dropped (330 of 4000, mostly very close encounters);
  this makes the test set slightly easier than the full distribution.
- **Split by initial condition:** 2570 / 550 / 550 trajectories
  (train / validation / test); no time step of a test trajectory is ever trained on.
- **Outputs:** position and velocity of bodies 1 and 2; body 3 follows from zero
  centre of mass and zero total momentum, so those laws hold exactly.
- **Loss:** MAE + α · mean |E − E₀| / |E₀|, E₀ known exactly from the initial
  condition (softening 0.01 inside the loss only).
- **Training:** Adam, lr 10⁻³ with cosine decay, batches of 32 trajectories,
  gradient clipping, best epoch chosen on validation.

## Limitations

- Two seeds per setting; the spreads in the table are only a rough guide.
- No hyperparameter tuning of either architecture; the MLP vs LSTM ranking
  holds for these sizes only.
- REBOUND/IAS15 instead of the arbitrary-precision Brutus used by Breen et al.,
  hence the quality cut.
- Positions are only accurate to ~0.01 before the first close encounter; this is
  a study of the method, not a usable replacement for an integrator.

## Credits and references

- Original course project: J. Haraldsson and O. Stommendal, "Project 2: The
  Three-body Problem – Solving a Chaotic Motion Problem Using Deep Neural
  Networks", TIF285 Learning from Data, Chalmers University of Technology
  (October 2024).
- P. G. Breen, C. N. Foley, T. Boekholt, S. Portegies Zwart, "Newton versus the
  machine: solving the chaotic three-body problem using deep neural networks",
  MNRAS 494, 2465 (2020), arXiv:1910.07291.
- H. Rein, S.-F. Liu, "REBOUND: an open-source multi-purpose N-body code for
  collisional dynamics", A&A 537, A128 (2012).
- H. Rein, D. S. Spiegel, "IAS15: a fast, adaptive, high-order integrator for
  gravitational dynamics", MNRAS 446, 1424 (2015).
- PyTorch, NumPy, Matplotlib.

MIT licence, see [LICENSE](LICENSE).
