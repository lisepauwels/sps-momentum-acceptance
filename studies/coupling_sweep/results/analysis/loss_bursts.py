"""Losses against delta of the sweep (bins of 5e-5): the bursts (peaks of prominence > 0.6 % of the losses), with per burst
the mean delta of the particles in their last block of 100 turns, where they are lost, |x| and |y| at the loss, and the model
tunes at the burst. The same for slow_sweep at MD speed (other tunes and chromaticities)."""
import collections

import numpy as np
from scipy.signal import find_peaks

from common import CASES, SLOW_SWEEP, load


def bursts(d, delta_sweep, prominence):
    lost = d['state'] <= 0
    at = d['at_turn'][lost]
    h, e = np.histogram(delta_sweep[at], bins=np.arange(-7e-3, 1e-6, 5e-5))
    pk, _ = find_peaks(h, prominence=prominence * lost.sum())
    return lost, at, h, e, pk


for case in CASES:
    d = load(case)
    ds = d['delta_sweep']
    lost, at, h, e, pk = bursts(d, ds, 0.006)
    centre = e[pk] + 2.5e-5
    qx = np.interp(centre, d['opt_delta'], d['opt_qx']) % 1
    qy = np.interp(centre, d['opt_delta'], d['opt_qy']) % 1
    print(f"== {case} (|C-| {float(d['cminus']):.4f}): bursts at delta {np.round(centre * 1e3, 2)} e-3, losses {h[pk]}, "
          f"model Qx {np.round(qx, 4)}, Qy {np.round(qy, 4)}")
    own = d['delta_block'][np.flatnonzero(lost), np.clip(at // int(d['block']) - 1, 0, None)]
    for p in pk:
        sel = (ds[at] >= e[p]) & (ds[at] < e[p + 1])
        el = collections.Counter(d['at_element'][lost][sel]).most_common(2)
        print(f"   {(e[p] + 2.5e-5) * 1e3:.2f}e-3: own delta (5/50/95 %) {np.percentile(own[sel], [5, 50, 95]).round(5)}, "
              f"elements {[(str(k), v) for k, v in el]}, median |x| {np.median(abs(d['x_lost'][lost][sel])) * 1e3:.1f} mm, "
              f"|y| {np.median(abs(d['y_lost'][lost][sel])) * 1e3:.1f} mm")

s = np.load(SLOW_SWEEP / 'slow0.03125.npz')
lost, at, h, e, pk = bursts(s, s['delta_sweep'], 0.006)
centre = e[pk] + 2.5e-5
print(f"== slow_sweep slow0.03125 (20.13 / 20.18, xi 1.0 / 0.35): N {len(s['state'])}, lost {lost.sum()}, bursts at "
      f"{np.round(centre * 1e3, 2)} e-3, losses {h[pk]}, model Qx {np.round(np.interp(centre, s['opt_delta'], s['opt_qx']) % 1, 4)}, "
      f"Qy {np.round(np.interp(centre, s['opt_delta'], s['opt_qy']) % 1, 4)}")
