"""Model tunes (opt_qx, opt_qy at the monitor, 4d twiss vs delta) against the measured BBQ tunes (NEG, xi_x = 1), per delta
bin: slow_sweep (20.13 / 20.18, xi 1.0 / 0.35) and this study (20.133 / 20.204, xi 0.93 / 0.23).
BBQ: Qx = median of the qx column per delta; Qy = median of the qy column within 0.03 of 0.2 per delta."""
import numpy as np
import pandas as pd

from common import BBQ_POINTS, COMBINED, SLOW_SWEEP

BINS = [(-1e-3, 0), (-2e-3, -1e-3), (-3e-3, -2e-3), (-4e-3, -3e-3), (-5e-3, -4e-3)]
b = pd.read_csv(BBQ_POINTS).query("side == 'NEG'")
h = b[['delta', 'qx']].drop_duplicates().groupby('delta').qx.median()
v = b[['delta', 'qy']][abs(b.qy - 0.2) < 0.03].groupby('delta').qy.median()
for name, f in [('slow_sweep', SLOW_SWEEP / 'test_slow0.03125.npz'), ('coupling_sweep c0.03', COMBINED / 'test_c0.03.npz')]:
    d = np.load(f)
    od, qx, qy = d['opt_delta'], d['opt_qx'] % 1, d['opt_qy'] % 1
    print(f"== {name}: qx {float(d['qx'])} qy {float(d['qy'])} xi {float(d['xi_x'])}/{float(d['xi_y'])}")
    for lo, hi in BINS:
        hs, vs = h[(h.index > lo) & (h.index <= hi)], v[(v.index > lo) & (v.index <= hi)]
        print(f"  delta ({lo:.0e},{hi:.0e}]: Qx BBQ {hs.mean():.4f} model {np.interp(hs.index, od, qx).mean():.4f} | "
              f"Qy BBQ {vs.mean():.4f} model {np.interp(vs.index, od, qy).mean():.4f}  (n {len(hs)}, {len(vs)})")
