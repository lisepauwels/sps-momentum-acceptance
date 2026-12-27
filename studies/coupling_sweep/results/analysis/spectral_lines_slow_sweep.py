"""The line measurement of spectral_lines.py (same windows, background, clean-window cut) on slow_sweep at MD speed
(slow0.03125: 10 000 particles, May 2026 orbit with quad rolls qr3, 20.13 / 20.18, xi 1.0 / 0.35, sr41). The signal is
the same (sum of x, y over the alive particles / particles at the start). The ratios to the background hardly depend on the
number of particles (test_c0.02 with 50 and cminus_c0.02 with 50 000 give about the same: line and background both come
from the random centroid), so they can be compared directly. slow_sweep sweeps at 0.5 Hz/turn until delta = -1e-3
(turn 880) and at MD speed after, so its -1..-2e-3 bin holds the change of speed. Qs from its turn-by-turn zeta."""
import numpy as np

import spectral_lines as S
from common import SLOW_SWEEP

d = np.load(SLOW_SWEEP / 'slow0.03125.npz')
alive = d['alive'] > 0
n0 = alive.shape[0]
sums = {k: np.where(alive, d[k], 0.).sum(axis=0) for k in 'xy'}
n_alive = alive.sum(axis=0)
z = d['zeta'][:200, :4096]
f = np.fft.rfftfreq(4096)
qs = np.median([f[1:][np.argmax(np.abs(np.fft.rfft(zz - zz.mean()))[1:])] for zz in z])
print(f'slow_sweep slow0.03125: {n0} particles, Qs {qs:.4f} (spectral_lines.py assumes {S.QS})')
S.QS = round(float(qs), 4)
S.show(S.table(sums, n0, d['delta_sweep'], d['opt_delta'], d['opt_qx'], d['opt_qy'], int(np.argmax(n_alive < 0.05 * n0))))
