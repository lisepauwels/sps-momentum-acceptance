"""Are the losses on synchrotron sidebands of the integer resonance, Qx - m Qs = 20?

Per turn-by-turn particle (5000 per case):
- its own Qs: peak of |rfft| of zeta (mean removed, Hann, zero-padded to 2**18) between 0.004 and 0.02, refined with a
  parabola through the three highest bins, over turns 0-16384 (all particles are alive and in the bucket then); and, as a
  check that it does not change during the sweep, over turns 16384-32768;
- its measured Qx at the loss: the last window before the loss (../tunes.py, <case>_tunes.npz: NAFF of normalised X, PX,
  243 turns, power-weighted mean of 12 harmonics).
r = (Qx - 20) / Qs; if the losses sit on sidebands, r is close to whole numbers. With c = mean(exp(2 pi i r)):
R = |c| says how much r mod 1 clusters (1: all at the same value, ~1/sqrt(N): no clustering) and off = arg(c) / 2 pi
where (in [-0.5, 0.5), 0 = at whole numbers); with the particle's own Qs and with the
median Qs of the bunch, per burst (the particles lost in the 5e-5 bin of delta_sweep of each burst, +- one bin).
Writes outputs/loss_sidebands_<case>.npz (per lost particle: qx, qs, r, delta_sweep at the loss)."""
import sys

import numpy as np
from scipy.signal import find_peaks

from common import CASES, COMBINED, HERE, load

PAD = 2**18
f = np.fft.rfftfreq(PAD)
band = (f > 0.004) & (f < 0.02)


def qs_of(z):
    z = z - z.mean()
    a = np.abs(np.fft.rfft(z * np.hanning(len(z)), n=PAD))
    i = np.flatnonzero(band)[np.argmax(a[band])]
    y0, y1, y2 = a[i - 1:i + 2]
    return f[i] + 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2) * (f[1] - f[0])


def R(r):
    c = np.mean(np.exp(2j * np.pi * r))
    return f'R {abs(c):.2f} off {np.angle(c) / (2 * np.pi):+.2f}'


for case in (sys.argv[1:] or CASES):
    d = load(case)
    t = np.load(COMBINED / f'{case}_tbt.npz')
    tu = np.load(COMBINED / f'{case}_tunes.npz')
    zeta = t['tbt_zeta']
    qs1 = np.array([qs_of(z[:16384]) for z in zeta])
    qs2 = np.array([qs_of(z[16384:32768]) for z in zeta])
    del zeta
    m = tu['lost']
    p, qx, turn_lost = tu['particle'][m], tu['qx'][m] - 20, tu['turn_lost'][m]
    qs = qs1[p]
    ds = d['delta_sweep'][np.minimum(turn_lost, len(d['delta_sweep']) - 1)]
    ok = np.isfinite(qx)
    p, qx, qs, ds = p[ok], qx[ok], qs[ok], ds[ok]
    r_own, r_med = qx / qs, qx / np.median(qs1)
    np.savez(HERE / 'outputs' / f'loss_sidebands_{case}.npz', particle=p, qx=qx, qs=qs, r_own=r_own, r_median=r_med,
             delta_sweep=ds)
    print(f"== {case}: Qs of the 5000 particles: median {np.median(qs1):.5f}, 5-95 % {np.percentile(qs1, [5, 95]).round(5)}; "
          f"change turns 0-16384 -> 16384-32768: median {np.median(qs2 - qs1):+.1e}, 95 % of |change| < {np.percentile(abs(qs2 - qs1), 95):.1e}")
    print(f"   {len(p)} lost particles with a tune: own Qs {R(r_own)}, median Qs {R(r_med)} "
          f"(no clustering: R ~{1 / np.sqrt(len(p)):.3f})")
    lost_all = d['state'] <= 0
    h, e = np.histogram(d['delta_sweep'][d['at_turn'][lost_all]], bins=np.arange(-7e-3, 1e-6, 5e-5))
    pk, _ = find_peaks(h, prominence=0.006 * lost_all.sum())
    for k in pk[::-1]:
        sel = (ds >= e[k - 1]) & (ds < e[k + 2])
        print(f"   burst {(e[k] + 2.5e-5) * 1e3:.2f}e-3: {sel.sum():4d} particles, measured Qx - 20 median {np.median(qx[sel]):.4f} "
              f"(5-95 % {np.percentile(qx[sel], 5):.4f}-{np.percentile(qx[sel], 95):.4f}), own Qs median {np.median(qs[sel]):.5f}; "
              f"r own Qs median {np.median(r_own[sel]):.2f} ({R(r_own[sel])}), r median Qs median {np.median(r_med[sel]):.2f} "
              f"({R(r_med[sel])})")
