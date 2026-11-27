#!/usr/bin/env bash
# run_coupling_maps_and_diagrams.sh
# ==================================
# 1. Build coupling sweep maps (generate_coupling_sweep_map.py) for the
#    baseline ("default" octupoles) and both octupole settings
#    (flattening_nl_chroma, q2_zero), for every seed already used by
#    run_rf_sweep_seeds.sh / run_rf_sweep_octupole_sets.sh.
# 2. Plot one tune diagram (up to 4th order, incl. skew) per (setting, seed)
#    with the corresponding death_turns.json data overlaid and the working
#    point (WPA) marked (plot_tune_diagram_with_deaths.py).
#
# Qx/Qy/xi_x/xi_y here match what rf_sweep.py actually used when generating
# the death-turn data (see run_config.json in results_sweeps_baseline/ and
# results_sweeps_octupoles/*/) -- xi_y=0.35 in particular, not rf_sweep.py's
# CLI default of 0.505/0.300 seen elsewhere in the repo.
#
# Set PYTHON_BIN to the xcoll conda env's python (needed for xtrack/xcoll):
#   PYTHON_BIN=/Users/lisepauwels/miniforge3/envs/xcoll/bin/python \
#       ./run_coupling_maps_and_diagrams.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"

SEEDS=(1 32 23 47 17 26 39 40 42 20)
OCTUPOLE_SETTINGS=(default flattening_nl_chroma q2_zero)

QX=20.13
QY=20.18
XI_X=0.505
XI_Y=0.35

echo "=== Step 1/2: building coupling sweep maps ==="
for setting in "${OCTUPOLE_SETTINGS[@]}"; do
  for seed in "${SEEDS[@]}"; do
    echo "--- octupole_setting=${setting} seed=${seed} ---"
    "$PYTHON_BIN" "$SCRIPT_DIR/generate_coupling_sweep_map.py" \
      --octupole-setting "$setting" \
      --seed "$seed" \
      --qx "$QX" --qy "$QY" --xi-x "$XI_X" --xi-y "$XI_Y"
  done
done

echo
echo "=== Step 2/2: plotting tune diagrams (max_order=4) with death-turn overlays ==="
"$PYTHON_BIN" "$SCRIPT_DIR/plot_tune_diagram_with_deaths.py" --setting all

echo
echo "Done. Figures saved in $SCRIPT_DIR/tune_diagrams/"
