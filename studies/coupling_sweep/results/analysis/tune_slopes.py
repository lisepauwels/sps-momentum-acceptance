"""Qx against delta where the BBQ fit uses it (rf_sweep_tunes.py, adjust(): Qx only for |delta| > --qx-exclude = 2e-3,
central Qx band, offset + slope of measured - model): slope dQx/ddelta and mean Qx of the BBQ (central band and normal
tune), of the model of the fit (bare line + md_20260526 error model, model_tunes_2.csv) and of the coupling_sweep line.
xi_x knob 1.0. The coupling_sweep optics only go to delta = +2.5e-3, so it has no POS value here."""
from pathlib import Path

import numpy as np
import pandas as pd

from common import load

TABLES = Path.home() / 'phd/data/bpms/figures/20250616/chroma_scan/bbq/rf_sweep/tables'
m = pd.read_csv(TABLES / 'model_tunes_2.csv').query('group == 1.0')
br = pd.read_csv(TABLES / 'qx_branches.csv').query('group == 1.0')
nt = pd.read_csv(TABLES / 'normal_tunes.csv').query("group == 1.0 and plane == 'H'")
d = load('cminus_c0.02')


def slope(x, y, lo, hi):
    k = (x >= lo) & (x <= hi)
    return np.polyfit(x[k], y[k], 1)[0], int(k.sum())


for side, lo, hi in [('NEG', -4.7e-3, -2e-3), ('POS', 2e-3, 5e-3)]:
    print(f'--- {side}, delta {lo:.1e}..{hi:.1e}')
    b, n = br[br.side == side], nt[nt.side == side]
    print('  BBQ Qx central band (used by the fit): slope %.1f (%d points)' % slope(b.delta.values, b.central.values, lo, hi))
    print('  BBQ Qx normal tune:                   slope %.1f (%d points)' % slope(n.delta.values, n.q.values, lo, hi))
    print('  model of the BBQ fit:                 slope %.1f (%d points)' % slope(m.delta.values, m.qx.values, lo, hi))
    k = (b.delta >= lo) & (b.delta <= hi)
    line = f'  mean Qx: BBQ central {b.central[k].mean():.4f}, fit model {np.interp(b.delta[k], m.delta, m.qx).mean():.4f}'
    if side == 'NEG':
        print('  coupling_sweep line (c0.02):          slope %.1f (%d points)' % slope(d['opt_delta'], d['opt_qx'] % 1, lo, hi))
        line += f", coupling_sweep {np.interp(b.delta[k], d['opt_delta'], d['opt_qx'] % 1).mean():.4f}"
    print(line)
