#!/usr/bin/env bash
# run_all.sh — run intensity-loss scan sequentially.
# The tracking step uses omp_num_threads=auto so each job uses all available cores.
#
# Usage:
#   ./run_all.sh                    # 2000 particles, all xi (0.4 0.6 0.9)
#   ./run_all.sh 2000 0.9           # 2000 particles, xi=0.9 only
#   ./run_all.sh 100 0.4 0.6 0.9   # 100 particles, all three xi
set -euo pipefail

NUM_PARTICLES=${1:-2000}
shift || true

if [ $# -gt 0 ]; then
    XI_VALUES=("$@")
else
    XI_VALUES=(0.4 0.6 0.9)
fi

SCRIPT="$(dirname "$0")/intensity_loss_scan_script.py"
PLANES=(DPpos DPneg)

for xi in "${XI_VALUES[@]}"; do
    for plane in "${PLANES[@]}"; do
        echo "=== xi=${xi}  plane=${plane}  N=${NUM_PARTICLES} ==="
        python "${SCRIPT}" "${plane}" "${xi}" "${xi}" "${NUM_PARTICLES}"
    done
done

echo "All done."
