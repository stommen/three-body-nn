"""Train every (model, alpha, seed) combination and save the trained weights.

python scripts/run_sweep.py [--epochs 150] [--workers 4]

Each run trains on the training split, picks its best epoch on the validation
split, and saves weights + training history to results/runs/. Nothing here
touches the test split; that is evaluate_and_plot.py's job.
Runs are independent, so they are spread over `workers` processes (1 thread each).
"""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

ALPHAS = [0.0, 0.01, 0.03, 0.1, 0.3, 1.0]
MODEL_NAMES = ["mlp", "lstm"]
SEEDS = [0, 1]
SPLIT_SEED = 0  # fixed: every run uses the same train/val/test split


def run_name(model, alpha, seed):
    return f"{model}_a{alpha:g}_s{seed}"


def one_run(args):
    model_name, alpha, seed, epochs, data_path, out_dir = args
    import torch

    torch.set_num_threads(1)
    from threebody import data, models, train

    out = Path(out_dir) / run_name(model_name, alpha, seed)
    if (out / "model.pt").exists():
        return f"{out.name}: already done"
    ds = data.load_dataset(data_path)
    split = data.split_indices(len(ds["ics"]), SPLIT_SEED)
    tr = data.to_model_arrays(ds, split["train"])
    va = data.to_model_arrays(ds, split["val"])

    train.set_seed(seed)  # seeds the weight initialisation too
    model = models.build_model(model_name)
    model, hist = train.train(model, tr, va, alpha=alpha, epochs=epochs, seed=seed)

    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "model.pt")
    hist.update(model=model_name, alpha=alpha, seed=seed, epochs=epochs,
                n_parameters=models.n_parameters(model))
    (out / "history.json").write_text(json.dumps(hist))
    return f"{out.name}: {hist['train_seconds']:.0f} s, best epoch {hist['best_epoch']}"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--data", default=str(ROOT / "data/threebody.npz"))
    p.add_argument("--out", default=str(ROOT / "results/runs"))
    a = p.parse_args()

    jobs = [(m, al, s, a.epochs, a.data, a.out) for s in SEEDS for al in ALPHAS for m in MODEL_NAMES]
    # LSTM runs are slower; start them first so the pool finishes evenly.
    jobs.sort(key=lambda j: j[0] != "lstm")
    with ProcessPoolExecutor(a.workers) as pool:
        for msg in pool.map(one_run, jobs):
            print(msg, flush=True)
