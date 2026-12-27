"""Which lines are in the spectra of the particles (../harmonics.py, <case>_harmonics.npz: 12 NAFF harmonics of the
normalised X - i PX and Y - i PY of every turn-by-turn particle, windows of 243 turns every 1000 turns).

Per window, the particle's own Qx and Qy: its strongest harmonic in H and in V; its own Qs: peak of the spectrum of its
zeta over turns 0-16384 (as loss_sidebands.py). Every harmonic is labelled (a, b, c) = a Qx + b Qy + c Qs (OMC-style
(a, b), folded into [0, 0.5]) with |a| + |b| <= 3, |c| <= 6 for the main line ((1,0) in H, (0,1) in V: the
synchrotron modulation of the tune gives sidebands out to about 6 Qs) and |c| <= 4 for the others, the nearest within
0.002 (ties: the lowest |a| + |b|, then |c|); else 'other'. Printed per plane and delta bin, summed per family (a, b)
over its sidebands c: the share of the summed relative amplitude (harmonic / strongest of its window and plane), the main
family left out (its share of all the amplitude is printed); the 8 largest. Where two families cross (e.g. 3Qx and
Qy + Qx in V near delta = -3e-3) the label goes to the nearest, so the shares there are mixed.

    python particle_lines.py [combined_dir] [case ...]
"""
import itertools
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TOL = 0.002
BINS = [(0, -2e-3), (-2e-3, -4e-3), (-4e-3, -5e-3), (-5e-3, -6e-3), (-6e-3, -7e-3)]
AB = sorted({(a, b) if (a, b) > (-a, -b) else (-a, -b) for a, b in itertools.product(range(-3, 4), repeat=2)
             if 0 < abs(a) + abs(b) <= 3}, key=lambda t: (abs(t[0]) + abs(t[1]), t))
LABELS = [(a, b, c) for a, b in AB for c in sorted(range(-6, 7) if (a, b) in [(1, 0), (0, 1)] else range(-4, 5), key=abs)]
PAD = 2**18
f_pad = np.fft.rfftfreq(PAD)
band = (f_pad > 0.004) & (f_pad < 0.02)


def fold(q):
    q = np.mod(q, 1)
    return np.minimum(q, 1 - q)


def qs_of(z):
    z = z - z.mean()
    a = np.abs(np.fft.rfft(z * np.hanning(len(z)), n=PAD))
    i = np.flatnonzero(band)[np.argmax(a[band])]
    y0, y1, y2 = a[i - 1:i + 2]
    return f_pad[i] + 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2) * (f_pad[1] - f_pad[0])


combined = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / 'combined'
cases = sys.argv[2:] or ['cminus_qr1', 'cminus_c0.02', 'cminus_c0.03']
for case in cases:
    h = np.load(combined / f'{case}_harmonics.npz')
    t = np.load(combined / f'{case}_tbt.npz')
    qs_particle = np.array([qs_of(z[:16384]) for z in t['tbt_zeta']])
    n = len(h['turn'])
    amp = {p: np.where(np.isfinite(h[f'amp_{p}']) & np.isfinite(h[f'freq_{p}']), h[f'amp_{p}'], 0.) for p in 'hv'}
    freq = {p: np.nan_to_num(h[f'freq_{p}'], nan=-1.) for p in 'hv'}
    good = (amp['h'].max(axis=1) > 0) & (amp['v'].max(axis=1) > 0)
    qx = freq['h'][np.arange(n), amp['h'].argmax(axis=1)]
    qy = freq['v'][np.arange(n), amp['v'].argmax(axis=1)]
    qs = qs_particle[h['particle']]
    pos = np.array([fold(a * qx + b * qy + c * qs) for a, b, c in LABELS])          # (label, window)
    print(f"\n== {case}: {good.sum()} windows of {len(np.unique(h['particle']))} particles, own Qs median {np.median(qs_particle):.4f}")
    for p, main in [('h', (1, 0)), ('v', (0, 1))]:
        rel = amp[p] / np.maximum(amp[p].max(axis=1, keepdims=True), 1e-300)
        lab = np.empty(freq[p].shape, dtype=int)
        for k in range(0, n, 5000):                                                 # chunks: (label, window, harmonic)
            d = np.abs(freq[p][None, k:k + 5000] - pos[:, k:k + 5000, None])
            d = np.where(d < TOL, d, np.inf)
            lab[k:k + 5000] = np.where(np.isfinite(d).any(axis=0), d.argmin(axis=0), -1)   # first in LABELS order
        # ties: argmin takes the first minimum; LABELS is ordered by |a| + |b|, then |c|
        print(f"  {'H' if p == 'h' else 'V'}: families other than the main {main}, share of their summed relative amplitude")
        for hi, lo in BINS:
            m = good & (h['delta_sweep'] <= hi) & (h['delta_sweep'] > lo)
            if not m.any():
                continue
            w, L = rel[m].ravel(), lab[m].ravel()
            fam = np.array(['other' if l < 0 else str(LABELS[l][:2]) for l in L])
            is_main = fam == str(main)
            total = w[~is_main].sum()
            shares = {}
            for k, x in zip(fam[~is_main], w[~is_main]):
                shares[k] = shares.get(k, 0.) + x
            top = sorted(shares.items(), key=lambda kv: -kv[1])[:8]
            txt = ', '.join(f"{k} {x / total * 100:.0f}%" for k, x in top)
            print(f"    delta {hi * 1e3:+.0f}..{lo * 1e3:+.0f}e-3 ({m.sum()} windows; main family {w[is_main].sum() / w.sum() * 100:.0f}% of all): {txt}")
