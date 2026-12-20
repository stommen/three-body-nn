#!/usr/bin/env bash
# Rebuild everything from scratch: data -> 24 training runs -> table + figures.
# About 1.5 h on a 4-core laptop CPU (no GPU needed).
set -euo pipefail
python scripts/generate_data.py
python scripts/run_sweep.py --epochs 150 --workers 4
python scripts/evaluate_and_plot.py
