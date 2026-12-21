# Design walkthrough

This file explains *why* the code looks the way it does, file by file, so that
every choice can be defended in an interview. Read it next to the code.

## 1. The physical problem (`threebody/data.py`)

**Setup (from Breen et al. 2020).** Three equal masses start at rest in a
plane. Body 1 sits at (1, 0), body 2 at a random point (x₂, y₂) in the left
half of the unit disc, and body 3 at −(r₁ + r₂) so the centre of mass is at the
origin. Units are G = m = 1.

*Why this setup?* Everything about a trajectory is fixed by just two numbers,
(x₂, y₂). That makes the learning problem "map 2 numbers + a time to a state",
which a small network can attempt, while the dynamics are still fully chaotic.

**Sampling.** `r = sqrt(u)`, `θ ∈ [π/2, 3π/2]`. Taking the square root makes
points uniform in *area*. Without it they bunch up near the centre, for the
same reason that rings near the centre of a dartboard are smaller.

**Integrator.** REBOUND's IAS15 (Rein & Spiegel 2015), an adaptive 15th-order
integrator. Breen et al. used Brutus, an arbitrary-precision code, which is not
pip-installable; IAS15 is the closest free substitute.

**Quality cut (`MAX_INTEGRATOR_ENERGY_ERROR = 1e-6`).** With zero initial
velocity the bodies fall towards each other, so near-collisions are common.
In a close encounter the time step has to shrink by orders of magnitude and
round-off accumulates. I checked: without a cut, ~3 % of trajectories have
relative energy errors above 10⁻³ and a few even fling a body out to |x| ≈ 1800
with a speed of ~350, which is the integrator failing, not physics. Training on
those would teach the network wrong physics. So every trajectory whose energy
is not conserved to 10⁻⁶ is dropped (330 of 4000, 8 %).
The TIF285 project faced the same issue with the Brutus data: there, about
1400 of 9000 trajectories that ended at (0, 0) for all particles were removed
before training. Cleaning out invalid simulations is a normal, documented step;
the point is to say how many and why.
*Honest caveat:* the cut removes some of the hardest close-encounter cases,
so the test set is slightly easier than the true distribution. The same cut is
applied to every split, so the comparison between models is fair.

**Time grid.** t ∈ [0, 5] with 101 points (Δt = 0.05). Breen et al. trained up
to t = 3.9; 5 time units is long enough for the error to grow by orders of
magnitude, which is what the horizon plot needs.

**Splitting by initial condition.** `split_indices` splits *trajectories*
(70 / 15 / 15), never individual time steps. If time steps from one trajectory
were in both train and test, the network could "interpolate" between
neighbouring snapshots it had already seen, and the test error would be far too
optimistic. That is the classic leakage mistake for time series.

## 2. What the networks predict (`threebody/physics.py`)

Each network outputs 8 numbers: (x, y, vₓ, v_y) of bodies 1 and 2. Body 3 is
then computed exactly: r₃ = −(r₁ + r₂), v₃ = −(v₁ + v₂).

*Why?* The centre of mass and total momentum are conserved and both zero here.
Building them into the output means the model can never break those two laws,
so the only conservation law left to learn is energy. It also cuts the output
size from 12 to 8.

*Why predict velocities at all?* Breen et al. and TIF285 predicted positions
only. Energy needs velocities (kinetic energy), so they have to come from
somewhere. Predicting them directly, and supervising them with the true
velocities, keeps the energy computation exact and simple. (An alternative is
differentiating the predicted positions with respect to t using autograd; it
only works for the MLP, so I kept one approach for both models.)

**Energy function.** E = Σ ½ m v² − Σ_{i<j} G m² / |rᵢ − rⱼ|. It is written
with plain arithmetic so the same function works for NumPy (evaluation, tests)
and PyTorch (training, where it must be differentiable). The unit test checks a
hand-computed configuration: bodies at x = 1, −1, 0 at rest give
E = −(½ + 1 + 1) = −2.5.

**Softening.** Inside the loss only, |r| is replaced by √(|r|² + ε²) with
ε = 0.01. If a bad prediction puts two bodies on top of each other, 1/r → ∞ and
one batch would wreck the training. Typical separations are 0.1 to 1, so ε
barely changes normal values (the test checks < 0.1 % change). Evaluation uses
ε = 0.

## 3. The models (`threebody/models.py`)

Both take the same input sequence, (t/T, x₂, y₂) at each of the 101 times, and
return the 8 outputs at each time. So they get exactly the same information.

- **Dense MLP**: 10 hidden layers × 128 ReLU units, as in Breen et al. and the
  TIF285 report. Every time point is processed independently: it is a function
  state(t) = f(t, x₂, y₂). The test `test_mlp_treats_time_points_independently`
  proves this property. 150 k parameters.
- **LSTM**: 2 layers, 128 hidden units, plus a linear head. It reads the times
  in order and carries a memory forward, so the output at time t can depend on
  what it computed earlier. `test_lstm_is_causal` checks that a change at a late
  time cannot affect earlier outputs. 201 k parameters, so the two models are of
  similar size.

*Intuition:* the MLP is like looking up a page in an atlas given the
coordinates; the LSTM is like following a route and updating your position as
you go. Since (t, x₂, y₂) already determines the answer, the "atlas" needs no
memory in principle; in practice the route-follower made smoother, more
accurate trajectories here (see section 6).

Note this LSTM is *not* autoregressive (it does not feed its own prediction back
in). An autoregressive model would accumulate its own errors step by step; this
design keeps the comparison with the MLP clean.

Time is scaled to [0, 1] so that all three inputs are of order one; the
positions in the initial condition already are.

## 4. The loss and training (`threebody/train.py`)

**Loss = MAE + α · mean(|E_pred − E₀| / |E₀|)**

- MAE (L1) as in TIF285 / Breen et al. It is less dominated by the rare huge
  velocities during close encounters than MSE would be (an error of 10 costs
  10, not 100).
- E₀ is exact: at t = 0 all bodies are at rest, so E₀ is just the potential
  energy of the initial positions.
- The energy term is *relative* drift, so trajectories with very negative E₀
  (bodies starting close) don't dominate.
- α = 0 is plain supervised learning; larger α pushes the network to conserve
  energy, even if that means fitting the data less well. This is a soft
  physics-informed constraint in the spirit of PINNs (Raissi et al. 2019).

**Optimiser.** Adam (lr 10⁻³) with cosine decay of the learning rate to zero
over training (Loshchilov & Hutter 2017). Large steps early, fine steps late,
without hand-tuned drop points.

**Batches = whole trajectories** (32 per batch). The MLP and LSTM then see
exactly the same data in every step, and the energy of every time point of a
trajectory is computed together.

**Gradient clipping** (norm 1). The 1/r term can produce a rare enormous
gradient; clipping caps the step size without changing its direction.

**Model selection.** After every epoch the validation loss is computed and the
best weights are kept. The test set is never used for any choice.

**Choosing α (fixed before looking at test results).** The best α for a model is
the one with the lowest *validation* energy drift among those whose validation
MAE is within 5 % of the α = 0 model. In words: "how much energy conservation
can I buy for almost no loss in accuracy?"

**Seeds.** Every run sets the NumPy and PyTorch seeds; each (model, α) is
trained with 2 seeds, and the table shows mean ± half the range, so you can see
whether a difference between α values is larger than seed-to-seed noise.

## 5. Evaluation (`threebody/evaluate.py`, `scripts/evaluate_and_plot.py`)

- **Error vs horizon**: position MAE at every time step, averaged over test
  trajectories. This is the most important figure.
- **Energy drift vs time** for each α. The median is plotted because the
  drift has a heavy tail: a few near-collisions give drifts of order 10–100.
  The table also gives the mean so nothing is hidden.
- **α trade-off**: test MAE against median drift for each α.
- **Sensitivity**: 100 test initial conditions nudged by δ = 10⁻³. True
  divergence comes from REBOUND, model divergence from the network. This
  separates *chaos* from *model error* (see below).

## 6. Interview questions, and how this code answers them

**Why does the error grow with horizon? Chaos or model error?**
At t = 0 the answer is (almost) the input, and every close encounter amplifies
small differences. In this data 94 % of test trajectories have a close encounter
(two bodies within 0.1 of each other), and the median time of the first one is
t ≈ 1.15 (interquartile range 0.8 to 1.45). That is exactly where the error
curve jumps by about a factor of 10.

The sensitivity figure separates the two causes. The black curve is how far two
*true* trajectories that start 10⁻³ apart drift apart: that is chaos, and it
grows about 100-fold by t = 5. The dotted curves are the networks' actual
errors, which are roughly 8 to 20 times larger than that chaotic divergence at
all times. So with this data and model size the error is mostly *model error*, not
the fundamental chaos limit: a perfect model with initial conditions known to
10⁻³ would do much better.

The solid coloured curves show a second, deeper point: when you nudge the
*network's* input by 10⁻³, its output moves about 10 times less than the true
system does by t = 5. A smooth network cannot reproduce exponential sensitivity;
it "averages over" the chaos. That is why such a surrogate can at best predict
the typical behaviour beyond a few crossing times, not the exact trajectory.
Intuition: chaos is like a weather forecast. Even a perfect model with a
slightly wrong starting point drifts off; a bad model drifts off sooner.

**Why did the LSTM beat the dense network here, and could it go the other
way?** In this run the LSTM had about 15 % lower test MAE (0.251 vs 0.296)
at similar size, consistently over both seeds. A plausible reason: the LSTM
produces the whole trajectory as one connected sequence, so neighbouring times
share computation and the output is smooth in time, whereas the MLP must
re-derive each time point from scratch. This is the opposite of the TIF285
result, where the LSTM models did worse than Dense_10. Differences that could
explain it: here the LSTM is fed (t, x₂, y₂) at every step instead of a single
initial position, it is larger (2 × 128 units vs 64), and it was trained for
150 epochs with a learning-rate schedule. The MLP could still win in other
settings: it can be queried at any single time without running through the
earlier ones, it is what Breen et al. tuned, and the input (t, x₂, y₂) already
determines the answer, so memory is not strictly needed. I did not tune either
architecture, so "LSTM better" is a result for these sizes, not a general law.

One LSTM weakness is visible in the horizon plot: a large error at t = 0. The
LSTM starts from an empty memory, so its very first output is its worst, even
though the true answer at t = 0 is just the initial condition. The MLP has no
such "cold start". A fix would be to initialise the LSTM's hidden state from
(x₂, y₂) with a small linear layer.

**How did you choose α, and what does the trade-off mean physically?** α was
chosen on the *validation* set with a rule fixed in advance (lowest energy
drift with at most 5 % worse MAE than α = 0). Every true trajectory lies on the
surface E = E₀ in phase space. The data term pulls the prediction towards the
true point; the energy term pulls it onto that surface. When the network cannot
hit the true point, being on the surface and being close to the point are
different goals, so energy improves while MAE gets worse; this is what the
TIF285 report saw. At α = 1 the MLP conserves energy very well but its MAE
nearly doubles: it has found states with the right energy that are not the
right states.

**How would you know it is good enough for real use?** Define the accuracy
needed and the horizon in advance, test on held-out (ideally out-of-distribution)
initial conditions, check conservation laws, compare against the cost of just
running the integrator (IAS15 takes ~10 ms per trajectory here), and report
failure cases (close encounters), not just averages.

## References

- P. G. Breen, C. N. Foley, T. Boekholt, S. Portegies Zwart, "Newton versus the
  machine: solving the chaotic three-body problem using deep neural networks",
  MNRAS 494, 2465 (2020). arXiv:1910.07291.
- H. Rein, S.-F. Liu, "REBOUND: an open-source multi-purpose N-body code for
  collisional dynamics", A&A 537, A128 (2012).
- H. Rein, D. S. Spiegel, "IAS15: a fast, adaptive, high-order integrator for
  gravitational dynamics", MNRAS 446, 1424 (2015).
- S. Hochreiter, J. Schmidhuber, "Long short-term memory", Neural Computation
  9, 1735 (1997).
- D. P. Kingma, J. Ba, "Adam: a method for stochastic optimization", ICLR (2015).
- I. Loshchilov, F. Hutter, "SGDR: stochastic gradient descent with warm
  restarts", ICLR (2017).
- M. Raissi, P. Perdikaris, G. E. Karniadakis, "Physics-informed neural
  networks", J. Comput. Phys. 378, 686 (2019).
