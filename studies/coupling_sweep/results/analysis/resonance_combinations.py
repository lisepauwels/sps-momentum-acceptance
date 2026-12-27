"""Which resonance combinations A Qx + B Qy + C Qs = n are crossed just before the particles are lost.

Every pair of spectral lines (line 1 at a1 Qx + b1 Qy + c1 Qs in one plane, line 2 at a2 Qx + b2 Qy + c2 Qs in the
other) that crosses a resonance p f1 + q f2 = n in the tune diagram is one combination A Qx + B Qy + C Qs = n of the
particle's own tunes, A = p a1 + q a2 etc. So all combinations with |A| + |B| <= 6, |C| <= 12 are scanned directly.

Per turn-by-turn particle: measured Qx, Qy per window (../tunes.py, <case>_tunes.npz, windows of 243 turns every 200,
turn at the window centre) and its own Qs (spectrum of zeta, turns 0-16384, as loss_sidebands.py). A crossing is where
floor(A Qx + B Qy + C Qs) changes between two successive windows of the same particle, at the mean of their turns.
For each lost particle, lag = turn of the loss - turn of a crossing. Enrichment = crossings with lag in [0, 1000) /
mean crossings per 1000 turns of lag in [1000, 6000): a combination crossed right before the losses more often than
earlier. Also printed: the share of lost particles with a crossing in [0, 1000). Caveat: tunes measured just before the
loss can be noisier (larger amplitude), which raises the crossing count of high-order combinations; the tune jitter
between successive windows is printed for the last 5 windows and earlier.

    python resonance_combinations.py [combined_dir] [case ...]
"""
import sys
from math import gcd
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PAD = 2**18
f_pad = np.fft.rfftfreq(PAD)
band = (f_pad > 0.004) & (f_pad < 0.02)
NEAR, FAR = 1000, (1000, 6000)
CONTROL = 3000
MAXOFF = 0.02
BURSTS = {'cminus_qr1': [-4.53e-3, -4.93e-3, -5.53e-3, -6.33e-3], 'cminus_c0.02': [-4.48e-3, -4.93e-3, -5.48e-3, -6.23e-3],
          'cminus_c0.03': [-4.38e-3, -4.78e-3, -5.33e-3, -6.08e-3]}   # loss_bursts.py


def qs_of(z):
    z = z - z.mean()
    a = np.abs(np.fft.rfft(z * np.hanning(len(z)), n=PAD))
    i = np.flatnonzero(band)[np.argmax(a[band])]
    y0, y1, y2 = a[i - 1:i + 2]
    return f_pad[i] + 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2) * (f_pad[1] - f_pad[0])


def combos():
    for A in range(0, 7):
        for B in range(-6, 7):
            if not 0 < abs(A) + abs(B) <= 6 or (A == 0 and B < 0):
                continue
            for C in range(-12, 13):
                if gcd(gcd(A, abs(B)), abs(C)) == 1:
                    yield A, B, C


def name(A, B, C):
    out = ''
    for v, q in [(A, 'Qx'), (B, 'Qy'), (C, 'Qs')]:
        if v:
            out += ('+' if v > 0 else '-') + ('' if abs(v) == 1 else str(abs(v))) + q
    return out.lstrip('+')


combined = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / 'combined'
cases = sys.argv[2:] or ['cminus_qr1', 'cminus_c0.02', 'cminus_c0.03']
for case in cases:
    tu = np.load(combined / f'{case}_tunes.npz')
    t = np.load(combined / f'{case}_tbt.npz')
    qs = np.array([qs_of(z[:16384]) for z in t['tbt_zeta']])
    p, turn, qx, qy = tu['particle'], tu['turn'], tu['qx'], tu['qy']
    assert np.all(np.diff(p) >= 0)
    lost_particles = np.unique(p[tu['lost']])
    life = np.zeros(qs.size, dtype=int)
    life[p] = tu['turn_lost']
    is_lost = np.zeros(qs.size, dtype=bool)
    is_lost[lost_particles] = True
    nxt = (p[1:] == p[:-1]) & is_lost[p[:-1]] & np.isfinite(qx[:-1] + qy[:-1] + qx[1:] + qy[1:])
    mid = 0.5 * (turn[:-1] + turn[1:])
    lag_all = life[p[:-1]] - mid
    last5 = lag_all < 5 * 200 + 243
    jit = np.abs(np.diff(qx))[nxt]
    print(f'\n== {case}: {len(lost_particles)} lost particles; |change of Qx| between windows: median '
          f'{np.median(jit[last5[nxt]]):.1e} in the last 5 windows, {np.median(jit[~last5[nxt]]):.1e} earlier')
    # windows: the last one before each loss, and the one about CONTROL turns earlier (same particle)
    last = np.flatnonzero(tu['lost'] & np.isfinite(qx) & np.isfinite(qy))
    first_of = np.searchsorted(p, p[last])
    ctrl = np.array([f + np.argmin(np.abs(turn[f:l + 1] - (turn[l] - CONTROL))) for f, l in zip(first_of, last)])
    ok = np.isfinite(qx[ctrl]) & np.isfinite(qy[ctrl]) & (turn[last] - turn[ctrl] > CONTROL / 2)
    last, ctrl = last[ok], ctrl[ok]
    ds = np.load(combined / f'{case}.npz')['delta_sweep']
    dl = ds[np.minimum(life[p[last]], len(ds) - 1)]
    groups = {'all lost': np.ones(len(last), bool)}
    for b0 in BURSTS.get(case, []):
        groups[f'burst {b0 * 1e3:+.2f}e-3'] = np.abs(dl - b0) < 1e-4
    print(f'  {len(last)} lost particles with tunes at the loss and {CONTROL} turns before. g = A Qx + B Qy + C Qs '
          f'(own tunes, last window before the loss); per group: R = |<exp(2 pi i g)>|, offset = arg / 2 pi (0: on '
          f'the resonance). Listed: R > 0.8 and |offset| < {MAXOFF}, |A| + |B| <= 4, |C| <= 6, lowest |A| + |B| + |C| first; '
          f'in brackets the offset {CONTROL} turns before the loss')
    for gname, gm in groups.items():
        rows = []
        for A, B, C in combos():
            if abs(A) + abs(B) > 4 or abs(C) > 6:
                continue
            z = np.mean(np.exp(2j * np.pi * (A * qx[last[gm]] + B * qy[last[gm]] + C * qs[p[last[gm]]])))
            zc = np.mean(np.exp(2j * np.pi * (A * qx[ctrl[gm]] + B * qy[ctrl[gm]] + C * qs[p[ctrl[gm]]])))
            off = np.angle(z) / 2 / np.pi
            if abs(z) > 0.8 and abs(off) < MAXOFF:
                rows.append((abs(A) + abs(B) + abs(C), abs(off), name(A, B, C), abs(z), off, np.angle(zc) / 2 / np.pi))
        n_tested = sum(1 for A, B, C in combos() if abs(A) + abs(B) <= 4 and abs(C) <= 6)
        print(f'   {gname} ({gm.sum()} particles): {len(rows)} of {n_tested} combinations '
              f'(at random about {n_tested * 2 * MAXOFF:.0f}):')
        print('     ' + ', '.join(f'{nm} {off:+.3f} ({offc:+.3f})' for _, _, nm, R, off, offc in sorted(rows)[:14]))
