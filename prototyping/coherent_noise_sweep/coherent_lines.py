"""
Centroid lines against delta of the sweep, next to the BBQ (16 June 2025, xi = 1, negative side):
A_H(Qx), A_V(Qx), A_V(Qy), each divided by its median for delta in (-1e-3, 0].

    python coherent_lines.py outputs/<file>.npz [figure dir]        (default: Figures/)

Centroid: raw cx, cy at the monitor, linear trend of the window removed (the orbit moves with the sweep), Hann,
FFT of 400 turns every 100 turns; line = largest bin within 0.02 of the model tune (Qx for H, Qx and Qy for V).
BBQ: amp_x of the H line, largest amp_y within 0.01 of Qx, largest amp_y above Qx + 0.03.
Writes <figure dir>/coherent_lines_<file>.png and prints the medians per delta band.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1] / 'studies' / 'emittance_exchange'
file = Path(sys.argv[1])
fig_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / 'Figures'
d = dict(np.load(file))
if 'cx' not in d:                                        # scan outputs: centroid from the saved particles
    alive = d['alive']
    d['n_alive_all'] = alive.sum(axis=0)
    for c in 'xy':
        d['c' + c] = np.where(alive, d[c], 0).sum(axis=0) / np.maximum(d['n_alive_all'], 1)
W, step = 400, 100
f = np.fft.rfftfreq(W)
stop = int(d['last_turn']) if 'last_turn' in d else len(d['cx'])
stop = min(stop, int(np.argmax(d['n_alive_all'] < 0.05 * d['n_alive_all'][0])) or stop)

rows = []
for s in range(0, stop - W, step):
    dl = d['delta_sweep'][s + W // 2]
    qx = np.interp(dl, d['opt_delta'], d['opt_qx']) % 1
    qy = np.interp(dl, d['opt_delta'], d['opt_qy']) % 1
    A = {}
    for c in ['cx', 'cy']:
        u = d[c][s:s + W]
        t = np.arange(W)
        u = u - np.polyval(np.polyfit(t, u, 1), t)
        A[c] = abs(np.fft.rfft(u * np.hanning(W))) / (W / 4) * 1e6          # um
    line = lambda a, q: a[abs(f - q) < 0.02].max()
    rows.append((dl, line(A['cx'], qx), line(A['cy'], qx), line(A['cy'], qy)))
sim = pd.DataFrame(rows, columns=['delta', 'AH_Qx', 'AV_Qx', 'AV_Qy'])

b = pd.read_csv(STUDY / 'data/bbq/tune_diagram_xi1.csv')
b = b[b.side == 'NEG']
rows = []
for t, g in b.groupby('t_ms'):
    qx = g.qx.iloc[0]
    v = g.drop_duplicates('qy')
    near, above = abs(v.qy - qx) < 0.01, v.qy > qx + 0.03
    rows.append((g.delta.iloc[0], g.amp_x.iloc[0], v.amp_y[near].max() if near.any() else np.nan,
                 v.amp_y[above].max() if above.any() else np.nan))
bbq = pd.DataFrame(rows, columns=['delta', 'AH_Qx', 'AV_Qx', 'AV_Qy'])

bands = [0, -1e-3, -2e-3, -3e-3, -4.5e-3]
for name, df in [('BBQ', bbq), ('simulation [um]', sim)]:
    df['band'] = pd.cut(df.delta, bands[::-1])
    print(name)
    print(df.groupby('band', observed=True)[['AH_Qx', 'AV_Qx', 'AV_Qy']].median().map(lambda x: f'{x:.3g}').to_string())

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
for ax, col, title in zip(axes, ['AH_Qx', 'AV_Qx', 'AV_Qy'], ['Qx line in H', 'Qx line in V', 'Qy line in V']):
    for df, label, style in [(bbq, 'BBQ', 'o'), (sim, 'simulation (centroid)', '-')]:
        ref = df[col][(df.delta <= 0) & (df.delta > -1e-3)].median()
        ax.plot(df.delta, df[col] / ref, style, ms=3, label=label)
    ax.set_yscale('log')
    ax.set_xlabel('δ of the sweep')
    ax.set_title(title)
    ax.set_xlim(0.2e-3, -4.6e-3)
axes[0].set_ylabel('Amplitude / amplitude at δ in (-1e-3, 0]')
axes[0].legend()
fig_dir.mkdir(parents=True, exist_ok=True)
fig.savefig(fig_dir / f'coherent_lines_{file.stem}.png', dpi=200, bbox_inches='tight')
print(f"Saved {fig_dir / f'coherent_lines_{file.stem}.png'}")
