"""
Tune diagram and waterfall of the centroid (mean of the alive particles at the monitor, as a BPM / the BBQ),
from an sc_sweep.py output with cx, cpx, cy, cpy.

    python centroid_plots.py outputs/<file>.npz <figure dir>

Centroid normalised with the closed orbit and W at the δ of the sweep; tune = strongest nafflib line in (0.02, 0.35),
in windows of 243 turns every 50 turns. Grey: model Q(δ). Star: first loss.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nafflib
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'studies/emittance_exchange/results'))
sys.path.insert(0, str(ROOT / 'helper_functions/tune_diagram_helpers'))
from common import load  # noqa: E402
from tune_diagram import TuneDiagram  # noqa: E402

d = load(Path(sys.argv[1]))
out = Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
window, step = 243, 50
if 'cx' not in d:                                        # older outputs: centroid from the saved particles
    n_alive = np.maximum(d['alive'].sum(axis=0), 1)
    for c in ['x', 'px', 'y', 'py']:
        d['c' + c] = np.where(d['alive'], d[c], 0).sum(axis=0) / n_alive
if 'kick_turns' not in d:
    d['kick_turns'] = np.array([], dtype=int)

stop = d['last']
delta = d['delta_sweep'][:stop]
z = np.array([d[c][:stop] - np.interp(delta, d['opt_delta'], d['opt_co'][:, i]) for i, c in enumerate(['cx', 'cpx', 'cy', 'cpy'])])
nearest = abs(d['opt_delta'][:, None] - delta).argmin(axis=0)
z = np.einsum('tab,bt->at', np.linalg.inv(d['opt_W'])[nearest], z)

rows = []
for s in range(0, stop - window, step):
    tunes = []
    for i in (0, 2):
        u, pu = z[i, s:s + window], z[i + 1, s:s + window]
        amp, freq = nafflib.harmonics(u - u.mean(), pu - pu.mean(), num_harmonics=5, window_order=2, window_type='hann')
        amp, freq = abs(np.asarray(amp)), np.asarray(freq)
        ok = (freq > 0.02) & (freq < 0.35)
        tunes.append(20 + freq[ok][np.argmax(amp[ok])] if ok.any() else np.nan)
    rows.append((s + window // 2, *tunes))
turn, qx, qy = np.array(rows).T

first_loss = d['delta_sweep'][d['first_loss']]
fig, ax = plt.subplots(figsize=(9, 7.5))
td = TuneDiagram(qx0=20.13, qy0=20.18, half_range=0.15, max_order=3, skew=True)
td.plot(ax=ax, show_working_point=False)
ax.plot(d['opt_qx'], d['opt_qy'], color='0.5', lw=2)
sc = ax.scatter(qx, qy, c=turn, s=10, cmap='plasma', zorder=6)
ax.plot(np.interp(first_loss, d['opt_delta'], d['opt_qx']), np.interp(first_loss, d['opt_delta'], d['opt_qy']), 'k*', ms=16, zorder=7)
td.finalize(ax)
fig.colorbar(sc, ax=ax, label='Turn')
fig.savefig(out / 'tune_diagram_centroid.png', dpi=200, bbox_inches='tight')

# Waterfall of the centroid, against the model tunes
fig, axs = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
for ax, i, q, name in zip(axs, (0, 2), ('opt_qx', 'opt_qy'), ('x', 'y')):
    spec, t = [], []
    for s in range(0, stop - 256, 32):
        u = z[i, s:s + 256]
        spec.append(abs(np.fft.rfft((u - u.mean()) * np.hanning(256))))
        t.append(s + 128)
    f = np.fft.rfftfreq(256)
    m = ax.pcolormesh(20 + f, d['delta_sweep'][t], np.log10(np.array(spec) + 1e-12), shading='auto', cmap='viridis')
    ax.plot(d[q], d['opt_delta'], 'w--', lw=1)
    ax.set_xlim(20.0, 20.35)
    ax.set_xlabel(f'Q{name}')
fig.colorbar(m, ax=axs, label='log10 |FFT|')
axs[0].set_ylabel('δ of the sweep')
axs[0].set_ylim(d['delta_sweep'][stop - 1], d['delta_sweep'][0])
fig.savefig(out / 'waterfall_centroid.png', dpi=200, bbox_inches='tight')

# Lines of the centroid as the BPM sees it (raw cx, cy, mean of the window removed), paired as in
# config_plots.tune_diagram_lines_raw, next to the BBQ. Only windows of 400 turns without a kick inside.
import config_plots  # noqa: E402
lines_window = 400
kicks = np.asarray(d['kick_turns'])
starts = np.arange(0, stop - lines_window, 100)
if len(kicks):
    starts = starts[[not ((kicks > s) & (kicks < s + lines_window)).any() for s in starts]]
bins = np.arange(0, 0.5005, 0.001)
tune = (bins[1:] + bins[:-1]) / 2
spectrum = {}
for q, plane in zip(['cx', 'cy'], 'HV'):
    spectrum[plane] = np.zeros((len(starts), len(tune)))
    for j, s in enumerate(starts):
        u = d[q][s:s + lines_window] * 1e3
        amp, freq = nafflib.harmonics(u - u.mean(), None, num_harmonics=10)
        spectrum[plane][j] = np.histogram(abs(np.asarray(freq)), bins, weights=abs(np.asarray(amp)))[0]
delta_w = d['delta_sweep'][starts + lines_window // 2]
# tune_diagram_lines_raw takes every second window: repeat each so that all are used
lines_out = out / 'centroid_lines'
lines_out.mkdir(exist_ok=True)
config_plots.tune_diagram_lines_raw(d, lines_out, tune, np.repeat(delta_w, 2),
                                    {p: np.repeat(v, 2, axis=0) for p, v in spectrum.items()})
(lines_out / 'tune_diagram_lines_raw.png').rename(out / 'tune_diagram_lines_raw_centroid.png')
lines_out.rmdir()
print(f'{len(starts)} windows without a kick')
print(f'Saved in {out}')
