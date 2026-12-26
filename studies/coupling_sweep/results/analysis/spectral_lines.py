"""Which lines are in the H and V spectra of the pickup-like signal (sum of x, y over all particles / particles at the start).
Lines labelled as OMC (omc3): (a, b) at a Qx + b Qy, folded into [0, 0.5]; model Qx, Qy at the delta of each window.
Windows of 2048 turns every 1024 (until 5 % is left), mean and linear trend removed, Hann, |rfft| zero-padded to 8192.
Per window: A(line) = largest |rfft| within 0.003 of the line, divided by the background (median of the spectrum between
0.3 and 0.45, away from 0.01 of every line up to third order and of the sidebands). A window counts for a line only when
no other line up to third order (|a| + |b| <= 3) and no synchrotron sideband (Qx, Qy +- m Qs, m = 1..4, Qs = 0.0115;
and Qs, 2 Qs) is within 0.006 of it. Printed: median of A / background over the counted windows of each delta bin
[counted windows / windows]."""
import itertools

import numpy as np

from common import BINS, CASES, bin_label, load

W, STEP, PAD, TOL, QS = 2048, 1024, 8192, 0.003, 0.0115
LOW = sorted({(a, b) if (a, b) > (-a, -b) else (-a, -b) for a, b in itertools.product(range(-3, 4), repeat=2)
              if 0 < abs(a) + abs(b) <= 3})
TESTS = {'x': [(1, 0), (0, 1), (0, 2), (2, 0), (3, 0)], 'y': [(0, 1), (1, 0), (3, 0), (0, 2), (2, 0)]}


def fold(q):
    q = np.mod(q, 1)
    return np.minimum(q, 1 - q)


for case in CASES:
    d = load(case)
    n0 = int(d['num_particles'])
    last = int(np.argmax(d['n_alive'] < 0.05 * n0))
    g = d['opt_delta']
    freqs = np.fft.rfftfreq(PAD)
    hann = np.hanning(W)
    t = np.arange(W) - (W - 1) / 2
    print(f"\n== {case} (|C-| {float(d['cminus']):.4f})")
    for plane in 'xy':
        u = d[f'sum_{plane}'][:last] / n0
        starts = np.arange(0, len(u) - W, STEP)
        dl = d['delta_sweep'][starts + W // 2]
        res = {c: [] for c in TESTS[plane]}
        for s, delta in zip(starts, dl):
            w = u[s:s + W] - u[s:s + W].mean()
            w = w - (w @ t) / (t @ t) * t
            sp = np.abs(np.fft.rfft(w * hann, n=PAD))
            qx, qy = np.interp(delta, g, d['opt_qx']) % 1, np.interp(delta, g, d['opt_qy']) % 1
            pos = {c: fold(c[0] * qx + c[1] * qy) for c in LOW}
            side = [fold(q + m * QS) for q in (qx, qy) for m in (-4, -3, -2, -1, 1, 2, 3, 4)] + [QS, 2 * QS]
            bg = (freqs > 0.3) & (freqs < 0.45)
            for v in list(pos.values()) + side:
                bg &= abs(freqs - v) > 0.01
            bg = np.median(sp[bg])
            for c in TESTS[plane]:
                clean = min(abs(pos[c] - o) for o in [pos[o] for o in LOW if o != c] + side) > 2 * TOL
                res[c].append(sp[abs(freqs - pos[c]) < TOL].max() / bg if clean else np.nan)
        print(f"  {'H' if plane == 'x' else 'V'}  line    " + '  '.join(f'{bin_label(hi, lo):>14}' for hi, lo in BINS))
        for c in TESTS[plane]:
            r = np.array(res[c])
            cells = []
            for hi, lo in BINS:
                m = (dl <= hi) & (dl > lo)
                v = r[m][~np.isnan(r[m])]
                cells.append(f'{np.median(v):7.1f} [{len(v):2d}/{m.sum():2d}]' if len(v) else f'      - [ 0/{m.sum():2d}]')
            print(f'     {str(c):>7}  ' + '  '.join(cells))
