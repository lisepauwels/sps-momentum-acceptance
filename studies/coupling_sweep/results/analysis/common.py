"""Paths and helpers shared by the analysis scripts (run from anywhere, conda env xcoll)."""
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
COMBINED = HERE.parent / 'combined'                                   # results/combined of this study
SLOW_SWEEP = HERE.parents[2] / 'slow_sweep/results/combined'          # studies/slow_sweep/results/combined
BBQ_POINTS = HERE.parents[1] / 'data/bbq/tune_diagram_xi1.csv'        # measured tunes, 16 June 2025, xi_x = 1
CASES = ['cminus_qr1', 'cminus_c0.02', 'cminus_c0.03']
BINS = [(0, -1e-3), (-1e-3, -2e-3), (-2e-3, -3e-3), (-3e-3, -4e-3), (-4e-3, -5e-3)]       # delta of the sweep


def load(case):
    return np.load(COMBINED / f'{case}.npz')


def bin_label(hi, lo):
    return f'{hi * 1e3:+.0f}..{lo * 1e3:+.0f}e-3'
