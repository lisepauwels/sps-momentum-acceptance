#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
OUTPUT_BASE="${OUTPUT_BASE:-$SCRIPT_DIR/results_sweeps}"
SEEDS=("$@")
PLANES=("DPpos" "DPneg")

if [ "${#SEEDS[@]}" -eq 0 ]; then
  SEEDS=(1 32 23 47 17 26 39 40 42 20)
fi

for plane in "${PLANES[@]}"; do
  for seed in "${SEEDS[@]}"; do
    case_dir="$OUTPUT_BASE/${plane}_seed${seed}"
    echo "[run_rf_sweep_seeds] Running plane=${plane} seed=${seed}"
    "$PYTHON_BIN" "$SCRIPT_DIR/rf_sweep.py" \
      --plane "$plane" \
      --seed "$seed" \
      --output-dir "$case_dir"
  done
done

echo "[run_rf_sweep_seeds] Done"
