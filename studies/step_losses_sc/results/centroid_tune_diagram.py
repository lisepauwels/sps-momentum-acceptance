"""
Tune diagram of the centroid as raw lines (BBQ 16 June 2025 next to the simulation), as the coupling_sweep figures
tune_diagram_lines_raw_centroid.png: harmonics.centroid of coupling_sweep/results (config_plots.tune_diagram_lines_raw).

    python centroid_tune_diagram.py <combined_dir> <fig_dir> [--cases ...]

Writes <fig_dir>/<case>/tune_diagram_lines_raw_centroid.png. The black line is the tune of the central machine (opt_qx).
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'coupling_sweep/results'))
import harmonics  # noqa: E402

a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
a.add_argument('combined_dir', type=Path)
a.add_argument('fig_dir', type=Path)
a.add_argument('--cases', nargs='*', help='file names without .npz (default: all in combined_dir)')
args = a.parse_args()

cases = args.cases or sorted(f.stem for f in args.combined_dir.glob('*.npz')
                             if not f.stem.endswith(('_tbt', '_harmonics')))
for case in cases:
    harmonics.centroid(args.combined_dir, args.fig_dir, case)
