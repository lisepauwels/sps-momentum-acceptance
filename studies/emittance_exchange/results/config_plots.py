"""
Plots of one config, in Figures/<config>/

    python config_plots.py sr41        (or: python config_plots.py all)

Dashed line: first loss. Grey: the slow part of the sweep. Also writes combined/summary_<config>.npz for overview.py.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nafflib
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm
from scipy.signal import find_peaks

from common import load, normalised, actions, coupling_line

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / 'helper_functions/tune_diagram_helpers'))
from tune_diagram import TuneDiagram

N_TUNES = 200        # particles used for the nafflib plots (slow); all particles in the others


def delta_axis(ax, d):
    ax.axvspan(d['slow_start'], d['slow_end'], color='0.9')
    ax.axvline(d['delta_sweep'][d['first_loss']], color='k', ls='--', lw=1)
    ax.set_xlim(d['delta_sweep'][0], d['delta_sweep'][d['last']])
    ax.set_xlabel('δ of the sweep')


def losses(d, out):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(d['delta_sweep'], d['n_alive'] / len(d['x']))
    delta_axis(ax, d)
    ax.set_ylabel('Surviving fraction')
    fig.savefig(out / 'losses.png', dpi=200, bbox_inches='tight')


def emittances(d, out):
    """Mean action per 100 turns, always the same particles: those still alive when 70 % is left"""
    stop = int(np.argmax(d['n_alive'] < 0.7 * len(d['x']))) // 100 * 100
    keep = np.flatnonzero(d['alive'][:, stop])
    J = actions(d, keep, stop).mean(axis=1).reshape(2, -1, 100).mean(axis=2)
    delta = d['delta_sweep'][:stop].reshape(-1, 100).mean(axis=1)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(delta, J[0], label='εx')
    ax.plot(delta, J[1], label='εy')
    delta_axis(ax, d)
    ax.set_ylabel('Normalised emittance [µm]')
    ax.legend()
    fig.savefig(out / 'emittances.png', dpi=200, bbox_inches='tight')
    return delta, J


def waterfall(d, out, window=256, step=32):
    """Spectrum of the centroid, as the BBQ: mean position of the particles alive in the window, Hann, |rfft|"""
    t = np.arange(window) - (window - 1) / 2
    starts = np.arange(0, d['last'] - window, step)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)
    for ax, q, plane in zip(axes, 'xy', 'HV'):
        w = []
        for s in starts:
            u = d[q][d['alive'][:, s + window - 1], s:s + window].mean(axis=0) * 1e6
            u = u - u.mean()
            u = u - (u @ t) / (t @ t) * t              # the orbit moves during the sweep
            w.append(abs(np.fft.rfft(u * np.hanning(window), n=1024)))
        im = ax.pcolormesh(np.fft.rfftfreq(1024), d['delta_sweep'][starts + window // 2], np.log10(np.array(w) + 1), cmap='jet')
        ax.axhline(d['delta_sweep'][d['first_loss']], color='w', ls='--', lw=1.2)
        ax.set_title(f'Q{plane}')
        ax.set_xlabel('Fractional tune')
        fig.colorbar(im, ax=ax, label='log10(Amplitude)')
    axes[0].set_ylabel('δ of the sweep')
    axes[0].set_ylim(d['delta_sweep'][0], d['delta_sweep'][d['last']])
    fig.savefig(out / 'waterfall.png', dpi=200, bbox_inches='tight')


def phase_space(z, turn, title, file):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for ax, q, i in zip(axes, 'xy', (0, 2)):
        sc = ax.scatter(z[i], z[i + 1], c=turn, s=1, cmap='plasma')
        ax.set_aspect('equal')
        ax.set_xlabel(f'{q} normalised [√µm]')
        ax.set_ylabel(f'p{q} normalised [√µm]')
        ax.set_title(title)
        fig.colorbar(sc, ax=ax, label='Turn')
    fig.savefig(file, dpi=200, bbox_inches='tight')


def phase_spaces(d, out):
    """One particle (the one that lives longest), and the bunch (every particle, every 100 turns)"""
    lifetime = d['alive'].sum(axis=1)
    has_optics = (d['delta'] >= d['opt_delta'][0]) & (d['delta'] <= d['opt_delta'][-1])

    n = int(np.argmax(lifetime))
    ok = has_optics[n, :lifetime[n]]
    phase_space(normalised(d, n, lifetime[n])[:, ok], np.flatnonzero(ok), f'particle {n}',
                out / 'phase_space_particle_normalised.png')

    z, turn = [], []
    for n in range(len(d['x'])):
        sel = np.arange(0, min(lifetime[n], d['last']), 100)
        sel = sel[has_optics[n, sel]]
        z.append(normalised(d, n, lifetime[n])[:, sel])
        turn.append(sel)
    z, turn = np.concatenate(z, axis=1), np.concatenate(turn)
    order = np.argsort(turn)
    phase_space(z[:, order], turn[order], f'{len(d["x"])} particles', out / 'phase_space_bunch_normalised.png')


def tune_diagram(d, out, window=243, step=200):
    """Tune of every particle (power-weighted mean of its 12 strongest lines) in windows of 3 synchrotron periods"""
    rows = []
    for n in range(min(N_TUNES, len(d['x']))):
        stop = int(d['alive'][n].sum())
        z = normalised(d, n, stop)
        for s in range(0, stop - window, step):
            tunes = []
            for i in (0, 2):
                u, pu = z[i, s:s + window], z[i + 1, s:s + window]
                amp, freq = nafflib.harmonics(u - u.mean(), pu - pu.mean(), num_harmonics=12, window_order=2, window_type='hann')
                power, freq = abs(np.asarray(amp))**2, np.asarray(freq)
                ok = (freq > 0.02) & (freq < 0.35)
                tunes.append(20 + power[ok] @ freq[ok] / power[ok].sum() if ok.any() else np.nan)
            rows.append((s + window // 2, *tunes))
    turn, qx, qy = np.array(rows).T
    first_loss = d['delta_sweep'][d['first_loss']]
    fig, ax = plt.subplots(figsize=(9, 7.5))
    td = TuneDiagram(qx0=20.13, qy0=20.18, half_range=0.15, max_order=3, skew=True)
    td.plot(ax=ax, show_working_point=False)
    ax.plot(d['opt_qx'], d['opt_qy'], color='0.5', lw=2)
    sc = ax.scatter(qx, qy, c=turn, s=6, cmap='plasma', zorder=6)
    ax.plot(np.interp(first_loss, d['opt_delta'], d['opt_qx']), np.interp(first_loss, d['opt_delta'], d['opt_qy']), 'k*', ms=16, zorder=7)
    td.finalize(ax)
    fig.colorbar(sc, ax=ax, label='Turn')
    fig.savefig(out / 'tune_diagram.png', dpi=200, bbox_inches='tight')


def bunch_spectrum_raw(d, out, window=400, step=100):
    """nafflib lines of every particle, x and y as the monitor sees them (only the mean of the window removed)"""
    bins = np.arange(0, 0.5005, 0.001)
    tune = (bins[1:] + bins[:-1]) / 2
    few = slice(0, N_TUNES)
    starts = np.arange(0, d['last'] - window, step)
    starts = starts[d['alive'][few][:, starts + window - 1].sum(axis=0) >= 5]
    delta = d['delta_sweep'][starts + window // 2]
    spectrum = {}
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)
    for ax, q, plane in zip(axes, 'xy', 'HV'):
        spectrum[plane] = np.zeros((len(starts), len(tune)))
        for j, s in enumerate(starts):
            u = d[q][few][d['alive'][few][:, s + window - 1], s:s + window].astype(float) * 1e3
            amp, freq = nafflib.multiparticle_harmonics(u - u.mean(axis=1, keepdims=True), None, num_harmonics=10)
            spectrum[plane][j] = np.histogram(abs(freq).ravel(), bins, weights=abs(amp).ravel())[0] / len(u)
        z = np.log10(spectrum[plane] + 1e-6)
        im = ax.pcolormesh(tune, delta, z, cmap='jet', vmin=z.max() - 2.5, vmax=z.max())
        ax.axhline(d['delta_sweep'][d['first_loss']], color='w', ls='--', lw=1.2)
        ax.set_xlim(0, 0.35)
        ax.set_title(f'Q{plane}')
        ax.set_xlabel('Fractional tune')
        fig.colorbar(im, ax=ax, label='log10(Amplitude [mm])')
    axes[0].set_ylabel('δ of the sweep')
    axes[0].set_ylim(d['delta_sweep'][0], d['delta_sweep'][d['last']])
    fig.savefig(out / 'bunch_spectrum_raw.png', dpi=200, bbox_inches='tight')
    return tune, delta, spectrum


def tune_diagram_lines_raw(d, out, tune, delta, spectrum, main=3):
    """Every Qx line in H with every line in V of the same window (the `main` strongest of each), next to the measured BBQ"""
    rows = []
    for j in range(0, len(delta), 2):
        qx = np.interp(delta[j], d['opt_delta'], d['opt_qx']) % 1
        qy = np.interp(delta[j], d['opt_delta'], d['opt_qy']) % 1
        found = {'H': [], 'V': []}
        for plane, q, other in [('H', qx, None), ('V', qy, qx), ('V', qx, qy)]:
            z = np.convolve(spectrum[plane][j], np.ones(3), 'same')        # a line can be split over neighbouring bins
            peaks, _ = find_peaks(z, height=0.005 * z.max(), distance=6)
            peaks = peaks[abs(tune[peaks] - q) < 0.03]
            if other is not None:                                          # in V: a line belongs to the nearest of Qx and Qy
                peaks = peaks[abs(tune[peaks] - q) < abs(tune[peaks] - other)]
            found[plane] += [(tune[i], z[i]) for i in peaks[np.argsort(z[peaks])[::-1][:main]]]
        rows += [(fx, fy, min(ax, ay)) for fx, ax in found['H'] for fy, ay in found['V']]
    bbq = pd.read_csv(HERE.parent / 'data/bbq/tune_diagram_xi1.csv')
    bbq = bbq[bbq.side == 'NEG']
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    for ax, title, (qx, qy, amp) in zip(axes, ['BBQ 16 June 2025, xi_x = 1', 'simulation'],
                                        [bbq[['qx', 'qy', 'amp']].to_numpy().T, np.array(rows).T]):
        td = TuneDiagram(qx0=0.15, qy0=0.19, half_range=(0.16, 0.2), max_order=4, skew=True)
        td.plot(ax=ax, show_working_point=False)
        if title == 'simulation':
            ax.plot(d['opt_qx'] % 1, d['opt_qy'] % 1, 'k', lw=2, zorder=7)
        order = np.argsort(amp)
        sc = ax.scatter(qx[order], qy[order], c=amp[order] / amp.max(), s=14, cmap='viridis', norm=LogNorm(1e-2, 1), zorder=6)
        td.finalize(ax, legend_fontsize=9)
        ax.set_xlim(-0.01, 0.25)
        ax.set_ylim(0, 0.25)
        ax.set_title(title)
        fig.colorbar(sc, ax=ax, label='min(A(Qx line), A(Qy line)) / max')
    fig.savefig(out / 'tune_diagram_lines_raw.png', dpi=200, bbox_inches='tight')


def exchange(d):
    """Change of Jx, Jy of every particle over the slow part: mean of 300 turns after it minus 300 turns before it"""
    i1 = int(np.argmin(abs(d['delta_sweep'] - d['slow_start'])))
    i2 = int(np.argmin(abs(d['delta_sweep'] - d['slow_end'])))
    J = actions(d, np.flatnonzero(d['alive'][:, i2 + 300]), i2 + 300)
    return J[:, :, i2:].mean(axis=2) - J[:, :, i1 - 300:i1].mean(axis=2)


if __name__ == '__main__':
    combined = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / 'combined'
    configs = [sys.argv[1]]
    if configs == ['all']:
        configs = [f.stem for f in sorted(combined.glob('*.npz')) if not f.stem.startswith('summary_')]
    for config in configs:
        out = combined.parent / 'Figures' / config
        out.mkdir(parents=True, exist_ok=True)
        d = load(combined / f'{config}.npz')
        losses(d, out)
        delta_J, J = emittances(d, out)
        waterfall(d, out)
        phase_spaces(d, out)
        tune_diagram(d, out)
        tune_diagram_lines_raw(d, out, *bunch_spectrum_raw(d, out))
        plt.close('all')
        delta_coupling, coupling = coupling_line(d)
        np.savez(combined / f'summary_{config}.npz', skewness=d['skewness'], slow_start=d['slow_start'], slow_end=d['slow_end'],
                 delta=d['delta_sweep'][:d['last']], alive=d['n_alive'][:d['last']] / len(d['x']),
                 delta_J=delta_J, J=J, dJ=exchange(d), delta_coupling=delta_coupling, coupling=coupling)
        print(f'{config}: {len(d["x"])} particles, first loss at delta = {d["delta_sweep"][d["first_loss"]]:.2e}')
