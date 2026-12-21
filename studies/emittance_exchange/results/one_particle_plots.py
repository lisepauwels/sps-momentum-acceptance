"""
Spectrum of one particle per config (scripts/one_particle.py), with the lines of the resonances.

    python one_particle_plots.py 20.108        (Qx of the run: 20.133, or 20.108 close to 2Qx - Qy)

In one_particle/, all with _Qx<Qx> at the end of the name:
spectrum_indiv_figs/spectrum_<config>, overview_spectra (sr41 and sr17, rolls x100), overview_skewness (2Qx - Qy lines of all sets)
Signal x - i px, normalised with beta and alpha: tunes from 0 to 1, no folding. Hann window.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nafflib
import numpy as np

OUT = Path(__file__).resolve().parent / 'one_particle'
RUN = f'Qx{sys.argv[1]}'
(OUT / 'spectrum_indiv_figs').mkdir(exist_ok=True)

# line (a, b) = a Qx + b Qy at which a resonance is seen, as in OMC (omc3, Franchi's thesis eqs. 3.27, 3.28)
LINES = {'x': {(1, 0): 'Qx', (0, 1): 'Qx−Qy', (-1, 1): '2Qx−Qy', (-1, -1): '2Qx+Qy', (-2, 0): '3Qx', (0, -2): 'Qx+2Qy', (0, 2): 'Qx−2Qy'},
         'y': {(0, 1): 'Qy', (1, 0): 'Qx−Qy', (2, 0): '2Qx−Qy', (-2, 0): '2Qx+Qy', (0, -2): '3Qy', (-1, -1): 'Qx+2Qy', (1, -1): 'Qx−2Qy'}}


def signal(d, q):
    u, pu = d[q] - d[q].mean(), d['p' + q] - d['p' + q].mean()
    return u - 1j * (d['alf' + q] * u + d['bet' + q] * pu)


def side(q, a, b, tune):
    """Side of the label: close to 2Qx - Qy, its line and the main line are too close for two centred labels"""
    none = runs['none']
    main = none['Qx'] if q == 'x' else none['Qy']
    other = (-none['Qx'] + none['Qy']) if q == 'x' else 2*none['Qx']
    if abs(main - other) > 0.04 or (a, b) not in [(1, 0), (-1, 1)] * (q == 'x') + [(0, 1), (2, 0)] * (q == 'y'):
        return 'center'
    return 'right' if tune < (main + other) / 2 else 'left'


def line_at(z, tune):
    """Complex amplitude of the line at this tune"""
    window = np.hanning(len(z))
    return np.sum(window * z * np.exp(-2j * np.pi * tune * np.arange(len(z)))) / window.sum()


def main_tune(z, tune):
    """Strongest nafflib line within 0.01 of the model tune"""
    amp, freq = nafflib.harmonics(z.real, -z.imag, num_harmonics=15)
    amp, freq = abs(np.asarray(amp)), np.asarray(freq) % 1
    near = abs(freq - tune) < 0.01
    return freq[near][np.argmax(amp[near])]


runs = {f.stem: dict(np.load(f)) for f in (OUT / 'data' / RUN).glob('*.npz')}
runs = dict(sorted(runs.items(), key=lambda item: item[1]['skewness']))
colours = plt.cm.ScalarMappable(plt.Normalize(0, 2.7), 'plasma')

for d in runs.values():
    d['z'] = {q: signal(d, q) for q in 'xy'}
    d['Qx'] = main_tune(d['z']['x'], d['qx'] % 1)
    d['Qy'] = main_tune(d['z']['y'], d['qy'] % 1)
    # phase of a line with respect to a * phase(Qx) + b * phase(Qy): the same for every config if nothing changes
    phase_x, phase_y = np.angle(line_at(d['z']['x'], d['Qx'])), np.angle(line_at(d['z']['y'], d['Qy']))
    d['lines'] = {(q, (a, b)): line_at(d['z'][q], a*d['Qx'] + b*d['Qy']) * np.exp(-1j * (a*phase_x + b*phase_y))
                  for q in 'xy' for a, b in LINES[q]}

# Spectrum per config, on top of the one without sextupole rolls
for name, run in runs.items():
    fig, axes = plt.subplots(2, 1, figsize=(13, 9), sharex=True)
    for ax, q in zip(axes, 'xy'):
        for label, d in {'none': runs['none'], name: run}.items():
            z = d['z'][q]
            spectrum = abs(np.fft.fft(np.hanning(len(z)) * z))
            ax.semilogy(np.arange(len(z)) / len(z), spectrum / spectrum.max(), lw=0.9, label=label)
        for (a, b), resonance in LINES[q].items():
            tune = (a*run['Qx'] + b*run['Qy']) % 1
            ax.axvline(tune, color='k', ls=':', lw=0.8)
            ax.text(tune, 1.01, f'{resonance}\n({a}, {b})', transform=ax.get_xaxis_transform(), ha=side(q, a, b, tune), va='bottom', fontsize=8)
        ax.set_ylabel(f'Amplitude in {q} / main line')
        ax.set_ylim(1e-6, 2)
        ax.legend(loc='upper right')
    axes[0].set_title(f'{name}, {RUN}', pad=32)
    axes[1].set_xlabel('Fractional tune')
    axes[1].set_xlim(0, 1)
    fig.savefig(OUT / 'spectrum_indiv_figs' / f'spectrum_{name}_{RUN}.png', dpi=200, bbox_inches='tight')
    plt.close(fig)

# Spectra of the strongest and the weakest set, rolls x100 (as in prototyping/emittance_exchange/roll_comparison)
fig, axes = plt.subplots(2, 1, figsize=(13, 9), sharex=True)
for ax, q in zip(axes, 'xy'):
    for name, label in [('sr41', 'sr41 x100 (strongest)'), ('sr17', 'sr17 x100 (weakest)')]:
        z = signal(np.load(OUT / 'data' / f'{RUN}_x100' / f'{name}.npz'), q)
        spectrum = abs(np.fft.fft(np.hanning(len(z)) * z))
        ax.semilogy(np.arange(len(z)) / len(z), spectrum / spectrum.max(), lw=0.9, label=label)
    for (a, b), resonance in LINES[q].items():
        tune = (a*runs['none']['Qx'] + b*runs['none']['Qy']) % 1
        ax.axvline(tune, color='k', ls=':', lw=0.8)
        ax.text(tune, 1.01, f'{resonance}\n({a}, {b})', transform=ax.get_xaxis_transform(), ha=side(q, a, b, tune), va='bottom', fontsize=8)
    ax.set_ylabel(f'Amplitude in {q} / main line')
    ax.set_ylim(1e-6, 2)
axes[0].legend(loc='upper right')
axes[0].set_title(f'Qx = {sys.argv[1]}, start at 3σ in x and y', pad=32)
axes[1].set_xlabel('Fractional tune')
axes[1].set_xlim(0, 1)
fig.savefig(OUT / f'overview_spectra_{RUN}.png', dpi=200, bbox_inches='tight')

# What the sextupole rolls add to the 2Qx - Qy lines, against skewness: |line - line of none| (complex), dashed: proportional
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
skewness = np.array([d['skewness'] for d in runs.values()])
for ax, (q, ab) in zip(axes, [('x', (-1, 1)), ('y', (2, 0))]):
    none = runs['none']['lines'][q, ab]
    added = np.array([abs(d['lines'][q, ab] - none) for d in runs.values()]) * 1e6
    total = np.array([abs(d['lines'][q, ab]) for d in runs.values()]) * 1e6
    ax.scatter(skewness, added, c=colours.to_rgba(skewness), s=70, edgecolor='k', zorder=3)
    slope = (skewness @ added) / (skewness @ skewness)
    ax.plot([0, 2.8], [0, 2.8 * slope], 'k--', lw=1)
    ax.set_xlim(-0.05, 2.8)
    ax.set_ylim(bottom=0)
    ax.set_xlabel('Skewness |h2001| / median')
    ax.set_ylabel(f'Added to the 2Qx−Qy line {ab} in {q} [µm]')
    print(f'{ab} in {q}: none {abs(none)*1e6:.1f} um, added up to {added.max():.2f} um ({100*added.max()/abs(none)/1e6:.2f} %), '
          f'slope {slope:.3f} um per unit, correlation {np.corrcoef(skewness, added)[0, 1]:.3f}, '
          f'total changes by {100*(total.min()/abs(none)/1e6 - 1):+.2f} to {100*(total.max()/abs(none)/1e6 - 1):+.2f} %')
fig.colorbar(colours, ax=axes, label='Skewness |h2001| / median')
fig.savefig(OUT / f'overview_skewness_{RUN}.png', dpi=200, bbox_inches='tight')
print('lost:', [name for name, d in runs.items() if d['lost']])
