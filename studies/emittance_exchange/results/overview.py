"""
Compare the configs, in Figures/: overview_intensity.png, overview_exchange.png, overview_tunes.png

    python overview.py        (after config_plots.py: reads combined/summary_<config>.npz)

Colour (plasma) = skewness of the config: |h2001| of its sextupole rolls (drives 2Qx - Qy) / median of the 50 sets, 0 = no rolls.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
combined = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / 'combined'
figures = combined.parent / 'Figures'

runs = {f.stem.removeprefix('summary_'): dict(np.load(f)) for f in combined.glob('summary_*.npz')}
runs = dict(sorted(runs.items(), key=lambda item: item[1]['skewness']))
colours = plt.cm.ScalarMappable(plt.Normalize(0, 2.7), 'plasma')


def finish(fig, axes, file):
    for ax in axes:                                       # panels against delta
        ax.axvspan(run['slow_start'], run['slow_end'], color='0.9', zorder=0)
        ax.set_xlim(2e-4, -6e-3)
        ax.set_xlabel('δ of the sweep')
    fig.colorbar(colours, ax=fig.axes, label='Skewness |h2001| / median')
    fig.savefig(figures / file, dpi=200, bbox_inches='tight')


# Intensity
fig, ax = plt.subplots(figsize=(9, 5.5))
for name, run in runs.items():
    ax.plot(run['delta'], run['alive'], color=colours.to_rgba(run['skewness']), label=name)
ax.set_ylabel('Surviving fraction')
ax.legend()
finish(fig, [ax], 'overview_intensity.png')

# Exchange: emittances against delta, and rms change of the action per particle over the slow part (error: bootstrap)
fig, axes = plt.subplots(1, 3, figsize=(20, 5.5))
rng = np.random.default_rng(0)
for name, run in runs.items():
    colour = colours.to_rgba(run['skewness'])
    for i, q in enumerate('xy'):
        axes[i].plot(run['delta_J'], run['J'][i], color=colour, label=name)
        axes[i].set_ylabel(f'ε{q} normalised [µm]')
    n = run['dJ'].shape[1]
    for i, marker in enumerate('os'):
        error = np.std([run['dJ'][i, rng.integers(0, n, n)].std() for _ in range(500)])
        axes[2].errorbar(run['skewness'], run['dJ'][i].std(), error, color=colour, marker=marker, ms=8, mec='k')
axes[0].legend()
axes[2].plot([], [], 'o', color='0.5', label='Jx')
axes[2].plot([], [], 's', color='0.5', label='Jy')
axes[2].set_xlabel('Skewness |h2001| / median')
axes[2].set_ylabel('rms change of J per particle, slow part [µm]')
axes[2].set_ylim(0)
axes[2].legend()
finish(fig, axes[:2], 'overview_exchange.png')

# Tunes: coupling, the same ratio exists in the BBQ. The 2Qx - Qy lines: one_particle_plots.py
fig, ax = plt.subplots(figsize=(9, 5.5))
for name, run in runs.items():
    ax.plot(run['delta_coupling'], run['coupling'], color=colours.to_rgba(run['skewness']), label=name)
ax.set_ylabel('Qx line in V / Qx line in H')
ax.set_ylim(0)
ax.legend()
finish(fig, [ax], 'overview_tunes.png')
