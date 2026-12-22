"""
Where the particles die in Qx, in Figures/loss_tunes.png. Qx of a particle: Q(δ) of the model optics (opt_delta, opt_qx)
at its own δ (monitor); Qx of the bunch: the same at the δ of the sweep. All configs together.
  left:  cumulative lost fraction against Qx - 20 at the turn of loss, particle and bunch; black: the Qx = 20 sweep of
         the stopband estimates (same orbit, knob tune; its δ is not saved per turn)
  right: against the δ of the sweep: fraction alive, and fraction of the bunch alive inside the stopband Qx - 20 < 0.04
Also writes combined/stopband_entry.npz: per config, the δ of the sweep where the first alive particle enters the
stopband (read by overview.py).

    python loss_tunes.py      (reads combined/<config>.npz)
"""
import gzip
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

STOPBAND_QX = 0.04          # half width of the Qx = 20 stopband, from the stopband estimates

HERE = Path(__file__).resolve().parent
combined = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / 'combined'
figures = combined.parent / 'Figures'
stopband = HERE.parents[1] / 'stopband_estimates/results/combined/20260526_dpp_0_qx0.json.gz'

q_particle, q_bunch, n_total = [], [], 0
alive_sum, inside_sum, entry = 0, 0, {}
for file in sorted(combined.glob('*.npz')):
    if file.stem.startswith(('summary_', 'stopband_')):
        continue
    d = np.load(file)
    qx = lambda delta: np.interp(delta, d['opt_delta'], d['opt_qx']) - 20
    lost = np.flatnonzero(d['state'] <= 0)
    turn = np.minimum(d['at_turn'][lost], len(d['delta_sweep']) - 1)    # last turn recorded by the monitor
    q_particle.append(qx(d['delta'][lost, turn]))
    q_bunch.append(qx(d['delta_sweep'][turn]))
    n_total += len(d['state'])

    alive = d['alive']
    inside = alive & (qx(d['delta']) < STOPBAND_QX)
    alive_sum = alive_sum + alive.sum(axis=0)
    inside_sum = inside_sum + inside.sum(axis=0)
    delta_sweep = d['delta_sweep']
    entry[file.stem] = delta_sweep[np.argmax(inside.any(axis=0))]
np.savez(combined / 'stopband_entry.npz', **entry)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
for q, ls, label in [(q_particle, '-', 'Qx at δ of the particle'), (q_bunch, '--', 'Qx at δ of the bunch')]:
    q = np.sort(np.concatenate(q))[::-1]
    ax1.plot(q, np.arange(1, len(q) + 1) / n_total, color='C0', ls=ls, label=label)
s = json.load(gzip.open(stopband))
lost = np.array(s['state']) <= 0
q = np.sort(s['q_start'] + s['dq_per_turn'] * np.array(s['at_turn'])[lost] - 20)[::-1]
ax1.plot(q, np.arange(1, len(q) + 1) / len(lost), color='k', ls='--', label='Stopband sweep, knob tune')
ax1.axvspan(STOPBAND_QX, 0, color='0.9', zorder=0)
ax1.set_xlim(0.08, 0)
ax1.set_xlabel('Qx - 20 at loss')
ax1.set_ylabel('Lost fraction')
ax1.legend()

n_configs = len(entry)
ax2.plot(delta_sweep, alive_sum / n_total, color='k', label='Alive')
ax2.plot(delta_sweep, inside_sum / n_total, color='C3', label=f'Alive, Qx - 20 < {STOPBAND_QX}')
ax2.set_xlim(2e-4, -6e-3)
ax2.set_xlabel('δ of the sweep')
ax2.set_ylabel('Fraction of the bunch')
ax2.legend()
fig.savefig(figures / 'loss_tunes.png', dpi=200, bbox_inches='tight')
print({k: round(float(v) * 1e3, 3) for k, v in entry.items()})
