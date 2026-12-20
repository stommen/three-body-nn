"""Generate the dataset: python scripts/generate_data.py [--n 4000] [--seed 2026]

Writes data/threebody.npz (not committed; regenerate it with this script).
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from threebody import data  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--n", type=int, default=4000, help="initial conditions to simulate")
parser.add_argument("--seed", type=int, default=2026)
parser.add_argument("--out", default="data/threebody.npz")
args = parser.parse_args()

t0 = time.perf_counter()
ds = data.generate_dataset(args.n, args.seed)
data.save_dataset(ds, args.out)
kept = len(ds["ics"])
print(f"simulated {args.n}, kept {kept}, rejected {int(ds['n_rejected'])} "
      f"(integrator energy error > {data.MAX_INTEGRATOR_ENERGY_ERROR:g}) in {time.perf_counter() - t0:.0f} s")
print(f"wrote {args.out}")
