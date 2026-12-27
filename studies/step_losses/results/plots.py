"""
Figures of the combined files of this study (format of scripts/script.py: sums per turn, actions per block, 5 particles
turn by turn per job).

    python plots.py <combined_dir> <fig_dir> [--cases test_qr1 test_c0.02 test_c0.03] [--shot 20250616_152320]

Per case, in <fig_dir>/<case>/:
  losses.png             surviving fraction against delta of the sweep
  emittances.png         mean Jx, Jy per block of 100 turns, always the same particles: those alive when 70 % is left
                         (as studies/emittance_exchange/results/config_plots.py)
  waterfall_centroid.png spectrum of the pickup-like signal (sum of x, y of the particles alive / particles at the start),
                         windows of 256 turns every 32, mean and linear trend removed, Hann, |rfft| zero-padded to 1024
  bbq_comparison[_waterfall].png   the same signal next to the BBQ shot, as studies/slow_sweep/results/bbq_comparison.py
Colours of the spectra: log10(A + 1), the same scale for all simulated panels of the cases plotted together (H, V, every
case), and one for the BBQ (H, V): from the largest value above a tune of 0.02 (|delta| < 5e-3) down by --decades-bbq
(2.5) or --decades-waterfall (4; waterfall_centroid and bbq_comparison_waterfall).
In <fig_dir>/<--compare-name, compare>/: the cases on top of each other: surviving fraction, emittances, amplitude of the Qx line in the
H and V spectra (largest |rfft| within 0.01 of the model Qx at the delta of the window); black dots (right axis, BBQ
counts): the measured Qx line of the xi_x = 1 shots (data/bbq/tune_diagram_xi1.csv, NEG): amp_x in H; in V the largest
amp_y of the V lines within 0.01 of the measured Qx. Both y axes of a panel span the same number of decades.
x axis until 5 % of the particles is left; dashed: first loss.
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[4] / 'data/bpms/bbq_framework'))
import bbq_core as B  # noqa: E402

WINDOW, STEP, PAD = 256, 32, 1024


def load(file):
    d = dict(np.load(file))
    d['name'] = file.stem
    # model optics: only those connected to delta = 0 (as emittance_exchange/results/common.py)
    g = d['opt_delta']
    i0 = np.argmin(abs(g))
    gaps = np.flatnonzero(np.diff(g) > 3e-4)
    first = max([i + 1 for i in gaps if i < i0], default=0)
    last = min([i + 1 for i in gaps if i >= i0], default=len(g))
    for k in ['opt_delta', 'opt_qx', 'opt_qy', 'opt_co', 'opt_W']:
        d[k] = d[k][first:last]
    n0 = int(d['num_particles'])
    d['first_loss'] = int(np.argmax(d['n_alive'] < n0))
    d['last'] = int(np.argmax(d['n_alive'] < 0.05 * n0)) or len(d['n_alive']) - 1
    d['end'] = int(np.argmax(d['n_alive'] == 0)) or len(d['n_alive'])      # last turn with particles
    block = int(d['block'])
    d['delta_block_sweep'] = d['delta_sweep'][block // 2::block][:d['Jx'].shape[1]]
    return d


def delta_axis(ax, d):
    ax.axvline(d['delta_sweep'][d['first_loss']], color='k', ls='--', lw=1)
    ax.set_xlim(d['delta_sweep'][0], d['delta_sweep'][d['last']])
    ax.ticklabel_format(axis='x', style='sci', scilimits=(-3, -3))
    ax.set_xlabel('δ of the sweep')


def emittance(d):
    """Mean Jx, Jy per block over the particles alive during the whole block when 70 % is left"""
    block, n0 = int(d['block']), int(d['num_particles'])
    stop = int(np.argmax(d['n_alive'] < 0.7 * n0)) // block
    keep = d['alive_block'][:, stop] == block
    return d['delta_block_sweep'][:stop], d['Jx'][keep, :stop].mean(axis=0), d['Jy'][keep, :stop].mean(axis=0)


def signal(d, plane):
    """pickup-like signal [um]: sum of the positions of the alive particles / particles at the start"""
    return d[f'sum_{plane}'][:d['end']] / int(d['num_particles']) * 1e6


def waterfall(u):
    """starts of the windows, tunes, |rfft| (mean and linear trend removed, Hann, zero-padded)"""
    starts = np.arange(0, len(u) - WINDOW, STEP)
    t = np.arange(WINDOW) - (WINDOW - 1) / 2
    hann = np.hanning(WINDOW)
    spectra = np.empty((len(starts), PAD // 2 + 1))
    for i, s in enumerate(starts):
        w = u[s:s + WINDOW] - u[s:s + WINDOW].mean()
        w = w - (w @ t) / (t @ t) * t
        spectra[i] = np.abs(np.fft.rfft(w * hann, n=PAD))
    return starts, np.fft.rfftfreq(PAD), spectra


def qx_line(d, plane):
    """delta of the windows and the largest amplitude within 0.01 of the model Qx"""
    starts, freqs, spectra = waterfall(signal(d, plane))
    delta = d['delta_sweep'][starts + WINDOW // 2]
    qx = np.interp(delta, d['opt_delta'], d['opt_qx']) % 1
    near = abs(freqs[None] - qx[:, None]) < 0.01
    return delta, np.where(near, spectra, 0).max(axis=1)


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(path)


def losses_plot(d, out):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(d['delta_sweep'], d['n_alive'] / int(d['num_particles']))
    delta_axis(ax, d)
    ax.set_ylabel('Surviving fraction')
    save(fig, out / 'losses.png')


def emittances_plot(d, out):
    delta, ex, ey = emittance(d)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(delta, ex, label='εx')
    ax.plot(delta, ey, label='εy')
    delta_axis(ax, d)
    ax.set_ylabel('Normalised emittance [µm]')
    ax.legend()
    save(fig, out / 'emittances.png')


def waterfall_plot(d, out, vmax, decades):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
    for ax, plane in zip(axes, 'xy'):
        starts, freqs, spectra = waterfall(signal(d, plane))
        im = ax.pcolormesh(freqs, d['delta_sweep'][starts + WINDOW // 2], np.log10(spectra + 1), cmap='jet',
                           shading='auto', vmin=vmax - decades, vmax=vmax)
        fig.colorbar(im, ax=ax, label='log10(Amplitude + 1)')
        ax.axhline(d['delta_sweep'][d['first_loss']], color='w', ls='--', lw=1.2)
        ax.set_title(f"{d['name']}, Q{'H' if plane == 'x' else 'V'}")
        ax.set_xlim(0, 0.5)
        ax.set_ylim(d['delta_sweep'][0], d['delta_sweep'][d['last']])
        ax.set_xlabel('Fractional tune')
    axes[0].set_ylabel('δ of the sweep')
    save(fig, out / 'waterfall_centroid.png')


class Simulated(B.Acquisition):
    """The pickup-like signal in the form of a BBQ acquisition (time 0 = start of the sweep)"""

    def __init__(self, d, frev_hz):
        self.n_turns = d['end']
        self.first_ms, self.frev_hz = 0.0, frev_hz
        self.ms_tags = np.arange(int(self.n_turns / frev_hz * 1e3) + 2) * frev_hz / 1e3
        self.raw = {'H': signal(d, 'x'), 'V': signal(d, 'y')}
        self.delta_sweep = d['delta_sweep']

    def delta(self, t_ms):
        return np.interp(np.asarray(t_ms) * self.frev_hz / 1e3, np.arange(len(self.delta_sweep)), self.delta_sweep)


BBQ_POINTS = pd.read_csv(HERE.parent / 'data/bbq/tune_diagram_xi1.csv').query("side == 'NEG'")


def delta_measured(t_ms):
    """radial steering 0 to -32 mm from 1515 to 3999 ms (config/md_20250616.py)"""
    return -np.clip((t_ms - 1515) / (3999 - 1515), 0, 1) * 32 / 1100e3 * 17.95**2


def spectra(acq, plane, style):
    """t_ms of the windows, tunes, |spectra| of an acquisition: waterfall() or bbq_core.fft_waterfall (2048 turns, 25 ms)"""
    if style == 'waterfall':
        starts = np.arange(0, acq.n_turns - WINDOW, STEP)
        _, freqs, sp = waterfall(acq.raw[plane][:acq.n_turns])
        return acq.time_of_turn(starts + WINDOW // 2), freqs, sp
    return B.fft_waterfall(acq, plane, 2048, 25.0)


def top(acq, to_delta, style, t_min_ms=-np.inf):
    """largest log10(A + 1) of H and V above a tune of 0.02, for |delta| < 5e-3"""
    out = []
    for plane in 'HV':
        t_ms, freqs, sp = spectra(acq, plane, style)
        keep = (t_ms >= t_min_ms) & (abs(to_delta(t_ms)) < 5e-3)
        out.append(np.log10(sp[keep][:, freqs > 0.02] + 1).max())
    return max(out)


def bbq_plot(d, out, meas, style, vmax_meas, vmax_sim, decades):
    """BBQ next to the simulation; colours: the same vmax for H and V (vmax_meas, vmax_sim), decades below it"""
    sim = Simulated(d, meas.frev_hz)
    fig, axes = plt.subplots(2, 2, figsize=(17, 10), sharex=True, sharey=True)
    for col, (acq, name, to_delta, vmax) in enumerate(((meas, f'BBQ {meas.shot}', delta_measured, vmax_meas),
                                                       (sim, d['name'], sim.delta, vmax_sim))):
        for ax, plane in zip(axes[:, col], 'HV'):
            t_ms, freqs, sp = spectra(acq, plane, style)
            if acq is meas:
                keep = t_ms >= 1515
                t_ms, sp = t_ms[keep], sp[keep]
            im = ax.pcolormesh(freqs, to_delta(t_ms), np.log10(sp + 1), cmap='jet', shading='auto',
                               vmin=vmax - decades, vmax=vmax)
            fig.colorbar(im, ax=ax, label='log10(Amplitude + 1)')
            if acq is sim:
                ax.axhline(d['delta_sweep'][d['first_loss']], color='w', ls='--', lw=1.2)
            ax.set_title(f'{name}, Q{plane}')
            ax.set_xlim(0, 0.5)
            ax.set_ylim(0, -5.8e-3)
    for ax in axes[:, 0]:
        ax.set_ylabel('δ of the sweep')
    for ax in axes[1]:
        ax.set_xlabel('Fractional tune')
    fig.tight_layout()
    save(fig, out / f"bbq_comparison{'_waterfall' if style == 'waterfall' else ''}.png")


def compare_plot(cases, out, name='compare'):
    fig, axes = plt.subplots(2, 2, figsize=(15, 9), sharex=True, gridspec_kw={'wspace': 0.45})
    sim_amp = {'x': [], 'y': []}
    for d in cases:
        label = f"{d['name']} (|C-| {float(d['cminus']):.4f})"
        line, = axes[0, 0].plot(d['delta_sweep'], d['n_alive'] / int(d['num_particles']), label=label)
        delta, ex, ey = emittance(d)
        axes[0, 1].plot(delta, ex, color=line.get_color())
        axes[0, 1].plot(delta, ey, color=line.get_color(), ls=':')
        for ax, plane in zip(axes[1], 'xy'):
            delta, amp = qx_line(d, plane)
            keep = delta >= d['delta_sweep'][d['last']]                  # until 5 % is left
            ax.plot(delta[keep], amp[keep], color=line.get_color(), lw=0.8)
            sim_amp[plane].append(amp[keep])
    axes[0, 0].set_ylabel('Surviving fraction')
    axes[0, 0].legend()
    axes[0, 1].set_ylabel('εx (solid), εy (dotted) [µm]')
    axes[1, 0].set_ylabel('Qx line in H [a.u.]')
    axes[1, 1].set_ylabel('Qx line in V [a.u.]')
    last = min(d['delta_sweep'][d['last']] for d in cases)
    for ax in axes.flat:
        ax.set_xlim(cases[0]['delta_sweep'][0], last)
    for ax in axes[1]:
        ax.set_yscale('log')
        ax.set_xlabel('δ of the sweep')
    bbq = BBQ_POINTS
    h = bbq[['delta', 'amp_x']].drop_duplicates()
    v = bbq[abs(bbq.qy - bbq.qx) < 0.01].groupby('delta', as_index=False)['amp_y'].max()
    for ax, (pts, col), plane in zip(axes[1], [(h, 'amp_x'), (v, 'amp_y')], 'xy'):
        tw = ax.twinx()
        tw.scatter(pts['delta'], pts[col], s=6, color='k', zorder=5)
        tw.set_yscale('log')
        tw.set_ylabel('BBQ [counts]')
        # both axes over the same number of decades, from the largest value of each down
        a = np.concatenate(sim_amp[plane])
        a, b = a[a > 0], pts[col].to_numpy()
        span = max(np.log10(a.max() / a.min()), np.log10(b.max() / b.min())) + 0.2
        ax.set_ylim(a.max() * 10**0.1 / 10**span, a.max() * 10**0.1)
        tw.set_ylim(b.max() * 10**0.1 / 10**span, b.max() * 10**0.1)
    save(fig, out / name / f'{name}.png')


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('combined_dir', type=Path)
    a.add_argument('fig_dir', type=Path)
    a.add_argument('--cases', nargs='*', help='file names without .npz (default: all in combined_dir)')
    a.add_argument('--shot', default='20250616_152320', help='BBQ shot of the chroma scan (NEG, xi_x = 1)')
    a.add_argument('--compare-name', default='compare', help='folder and file name of the comparison figure')
    a.add_argument('--decades-bbq', type=float, default=2.5, help='colour range of the bbq-style figures [decades]')
    a.add_argument('--decades-waterfall', type=float, default=4.0, help='colour range of the waterfall-style figures')
    args = a.parse_args()

    names = args.cases or sorted(f.stem for f in args.combined_dir.glob('*.npz') if not f.stem.endswith('_tbt'))
    cases = [load(args.combined_dir / f'{n}.npz') for n in names]

    # colours: one vmax for all simulated panels of the cases plotted together (H, V, every case), one for the BBQ (H, V)
    meas = B.Acquisition(B.DATA_ROOT / '20250616/chroma_scan/NEG' / f'bbq_{args.shot}.parquet')
    meas.shot = args.shot
    decades = {'bbq': args.decades_bbq, 'waterfall': args.decades_waterfall}
    vmax_meas = {st: top(meas, delta_measured, st, 1515) for st in decades}
    vmax_sim = {st: max(top(Simulated(d, meas.frev_hz), Simulated(d, meas.frev_hz).delta, st) for d in cases) for st in decades}
    print('colour scale (vmax, log10(A + 1)): BBQ', vmax_meas, 'simulation', vmax_sim, flush=True)
    for d in cases:
        out = args.fig_dir / d['name']
        losses_plot(d, out)
        emittances_plot(d, out)
        waterfall_plot(d, out, vmax_sim['waterfall'], decades['waterfall'])
        for st in decades:
            bbq_plot(d, out, meas, st, vmax_meas[st], vmax_sim[st], decades[st])
    compare_plot(cases, args.fig_dir, args.compare_name)


if __name__ == '__main__':
    main()
