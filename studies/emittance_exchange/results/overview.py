"""
Compare the configs, in Figures/: overview_skewness.png, overview_intensity.png, overview_emittances.png, overview_ex_plus_2ey.png, overview_ex_plus_ey.png, overview_dJ.png, overview_tunes.png

    python overview.py        (after config_plots.py: reads combined/summary_<config>.npz)

Colour = skewness of the config: |h2001| of its sextupole rolls (drives 2Qx - Qy) / median of the 50 sets, 0 = no rolls.
overview_skewness.png gives the skewness of every config by name; the other plots only have the colour scale.
εx / Jx: solid line and circles, εy / Jy: dashed line and squares.
Emittance plots: red band from where the first particle is in the Qx stopband (combined/stopband_entry.npz, loss_tunes.py).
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
norm = plt.Normalize(0, 2.7)
colours = plt.cm.ScalarMappable(norm, 'plasma')
# δ of the sweep where the first alive particle is in the Qx stopband (loss_tunes.py), the same for all configs
entry_file = combined / 'stopband_entry.npz'
stopband_entry = min(np.load(entry_file).values()) if entry_file.exists() else None


def mark_stopband(ax):
    """Shade the part of the sweep from where particles are in the Qx stopband"""
    if stopband_entry is not None:
        ax.axvspan(stopband_entry, -6e-3, color='C3', alpha=0.08, zorder=0, label='Particles in Qx stopband')


def finish(fig, axes, file):
    for ax in axes:                                       # panels against delta
        ax.axvspan(run['slow_start'], run['slow_end'], color='0.9', zorder=0)
        ax.set_xlim(2e-4, -6e-3)
        ax.set_xlabel('δ of the sweep')
    fig.colorbar(colours, ax=fig.axes, label='Skewness |h2001| / median')
    fig.savefig(figures / file, dpi=200, bbox_inches='tight')


# Skewness of every config, strongest first, in the colours of the other plots
fig, ax = plt.subplots(figsize=(10, 4))
ranking = sorted(runs, key=lambda name: runs[name]['skewness'], reverse=True)
skewness = [float(runs[name]['skewness']) for name in ranking]
ax.bar(range(len(ranking)), skewness, color=colours.to_rgba(skewness))
ax.set_xticks(range(len(ranking)), ranking, rotation=90, fontsize=8)
ax.set_xlabel('Config')
ax.set_ylabel('Skewness |h2001| / median')
fig.savefig(figures / 'overview_skewness.png', dpi=200, bbox_inches='tight')


# Intensity
fig, ax = plt.subplots(figsize=(9, 5.5))
for name, run in runs.items():
    ax.plot(run['delta'], run['alive'], color=colours.to_rgba(run['skewness']))
ax.set_ylabel('Surviving fraction')
finish(fig, [ax], 'overview_intensity.png')

# Emittances against delta: εx solid, εy dashed, first loss dotted
fig, ax = plt.subplots(figsize=(9, 5.5))
for name, run in runs.items():
    for i, ls in enumerate(['-', '--']):
        ax.plot(run['delta_J'], run['J'][i], color=colours.to_rgba(run['skewness']), ls=ls)
    ax.axvline(run['delta'][np.argmax(run['alive'] < 1)], color=colours.to_rgba(run['skewness']), ls=':')   # first loss
ax.plot([], [], 'k-', label='εx')
ax.plot([], [], 'k--', label='εy')
ax.plot([], [], 'k:', label='First loss')
mark_stopband(ax)
ax.set_ylabel('Normalised emittance [µm]')
ax.legend()
finish(fig, [ax], 'overview_emittances.png')

# Sums of the emittances: εx + 2εy (constant on 2Qx - Qy) and εx + εy (constant on coupling), first loss dotted
for weight, label, file in [(2, 'εx + 2εy', 'overview_ex_plus_2ey.png'), (1, 'εx + εy', 'overview_ex_plus_ey.png')]:
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for name, run in runs.items():
        ax.plot(run['delta_J'], run['J'][0] + weight * run['J'][1], color=colours.to_rgba(run['skewness']))
        ax.axvline(run['delta'][np.argmax(run['alive'] < 1)], color=colours.to_rgba(run['skewness']), ls=':')
    ax.plot([], [], 'k:', label='First loss')
    mark_stopband(ax)
    ax.legend()
    ax.set_ylabel(f'{label} normalised [µm]')
    finish(fig, [ax], file)

# Spread of the change of J per particle over the slow part (std over the particles, error: bootstrap)
fig, ax = plt.subplots(figsize=(9, 5.5))
rng = np.random.default_rng(0)
for name, run in runs.items():
    n = run['dJ'].shape[1]
    for i, marker in enumerate('os'):
        error = np.std([run['dJ'][i, rng.integers(0, n, n)].std() for _ in range(500)])
        ax.errorbar(run['skewness'], run['dJ'][i].std(), error, color=colours.to_rgba(run['skewness']), marker=marker, ms=8, mec='k')
ax.plot([], [], 'o', color='0.5', mec='k', label='Jx')
ax.plot([], [], 's', color='0.5', mec='k', label='Jy')
ax.set_xlabel('Skewness |h2001| / median')
ax.set_ylabel('std of ΔJ per particle, slow part [µm]')
ax.set_ylim(0)
ax.legend()
finish(fig, [], 'overview_dJ.png')

# Tunes: coupling, the same ratio exists in the BBQ. The 2Qx - Qy lines: one_particle_plots.py
fig, ax = plt.subplots(figsize=(9, 5.5))
for name, run in runs.items():
    ax.plot(run['delta_coupling'], run['coupling'], color=colours.to_rgba(run['skewness']))
ax.set_ylabel('Qx line in V / Qx line in H')
ax.set_ylim(0)
finish(fig, [ax], 'overview_tunes.png')
