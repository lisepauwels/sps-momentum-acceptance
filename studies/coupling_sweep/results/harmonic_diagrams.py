"""
Spectral lines of the BBQ, of the simulated centroid and of the turn-by-turn particles, side by side

    python harmonic_diagrams.py <combined_dir> <fig_dir> [--cases ...] [--shot 20250616_152320]

BBQ and centroid: exactly the spectra of bbq_comparison.png (plots.py: bbq_core.fft_waterfall, 2048 turns every 25 ms,
log10(A + 1), colours from the largest value above a tune of 0.02 for |delta| < 5e-3, BBQ_DECADES below it; the BBQ from
the start of the sweep, 1515 ms, until the beam is gone: rms of H below 10 x the noise floor of the last 500 ms; delta
from the radial steering, plots.delta_measured). Lines for the tune diagram: the peaks of each of those spectra (above
a tune of 0.003) that are inside that colour range, at most 12, amplitude relative to the strongest of the window.
Particles: <combined_dir>/<case>_harmonics.npz from harmonics.py (NAFF of the normalised X - i PX, Y - i PY, windows of
243 turns every 1000, 12 harmonics, amplitude relative to the strongest), all harmonics or only the strongest per plane
(main: the particle's tunes); waterfall: amplitude-weighted histogram of |f| against delta, 4 decades.
Tune diagram: every H line paired with every V line of the same window, weight min(relative amplitudes), log colour,
4 decades below the maximum of each panel.
Figures in <fig_dir>/<case>/:
- harmonics_comparison_waterfall.png: rows H, V; columns BBQ, centroid (as bbq_comparison.png), particles;
- harmonics_comparison_tune_diagram.png: BBQ, centroid, particles (all lines), particles (main line);
- harmonics_centroid_tune_diagram.png, harmonics_particles_main_tune_diagram.png;
and <fig_dir>/bbq/harmonics_bbq_tune_diagram.png.
"""
import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np
from scipy.signal import find_peaks

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / 'helper_functions/tune_diagram_helpers'))
from tune_diagram import TuneDiagram  # noqa: E402

import plots  # noqa: E402

NH, DECADES, BBQ_DECADES = 12, 4, 2.5
FBINS = np.arange(0, 0.5005, 0.002)
TBINS = np.arange(0, 0.5005, 0.0025)
SWEEP_MS = (1515, 3999)
NOISE = 10


def fft_view(acq, to_delta, t_range):
    """bbq_comparison spectra of H and V in t_range; vmax as plots.top; the peaks of each window inside the colours"""
    vmax = plots.top(acq, to_delta, 'bbq', t_range[0])
    out = {'vmax': vmax}
    for p, plane in [('h', 'H'), ('v', 'V')]:
        t_ms, freqs, sp = plots.spectra(acq, plane, 'bbq')
        keep = (t_ms >= t_range[0]) & (t_ms <= t_range[1])
        t_ms, sp = t_ms[keep], sp[keep]
        logA = np.log10(sp + 1)
        f, a = np.full((len(t_ms), NH), np.nan), np.zeros((len(t_ms), NH))
        for j in range(len(t_ms)):
            k, _ = find_peaks(logA[j])
            k = k[(freqs[k] > 0.003) & (freqs[k] <= 0.5) & (logA[j, k] > vmax - BBQ_DECADES)]
            k = k[np.argsort(sp[j, k])[::-1][:NH]]
            f[j, :len(k)], a[j, :len(k)] = freqs[k], sp[j, k]
        out[p] = dict(freqs=freqs, logA=logA, delta=to_delta(t_ms))
        out[f'freq_{p}'], out[f'amp_{p}'] = f, a
        out['delta'] = to_delta(t_ms)
    return out


def bbq(shot):
    meas = plots.B.Acquisition(plots.B.DATA_ROOT / '20250616/chroma_scan/NEG' / f'bbq_{shot}.parquet')
    meas.shot = shot
    starts = np.arange(int(meas.turn_of_time(SWEEP_MS[0])), int(meas.turn_of_time(SWEEP_MS[1])), 400)
    rms = np.array([np.std(meas.raw['H'][s:s + 400]) for s in starts])
    t = meas.time_of_turn(starts)
    gone = np.flatnonzero(rms < NOISE * np.median(rms[t > SWEEP_MS[1] - 500]))
    t_end = t[gone[0]] if gone.size else SWEEP_MS[1]
    print(f'BBQ {shot}: beam gone at {t_end:.0f} ms', flush=True)
    return meas, fft_view(meas, plots.delta_measured, (SWEEP_MS[0], t_end))


def particles(combined, case):
    h = np.load(combined / f'{case}_harmonics.npz')
    return {k: h[k] for k in ['freq_h', 'amp_h', 'freq_v', 'amp_v']} | {'delta': h['delta_sweep'],
                                                                        'n': len(np.unique(h['particle']))}


def relative(h, main=False):
    """per plane: |f| and amplitude relative to the strongest line of the window; main: only that one"""
    out = {}
    for p in 'hv':
        f, a = h[f'freq_{p}'], np.where(np.isfinite(h[f'amp_{p}']) & np.isfinite(h[f'freq_{p}']), h[f'amp_{p}'], 0.)
        rel = a / np.maximum(a.max(axis=1, keepdims=True), 1e-300)
        if main:
            k = a.argmax(axis=1)
            idx = np.arange(len(f))
            f, rel = f[idx, k][:, None], np.where(a[idx, k] > 0, 1., 0.)[:, None]
        out[p] = (f, rel)
    return out


def pair_hist(r):
    (fh, wh), (fv, wv) = r['h'], r['v']
    H = np.zeros((len(TBINS) - 1, len(TBINS) - 1))
    for k in range(0, len(fh), 20000):
        a, b = fh[k:k + 20000], fv[k:k + 20000]
        X = np.broadcast_to(a[:, :, None], (len(a), a.shape[1], b.shape[1]))
        Y = np.broadcast_to(b[:, None, :], X.shape)
        W = np.minimum(wh[k:k + 20000][:, :, None], wv[k:k + 20000][:, None, :])
        ok = np.isfinite(X) & np.isfinite(Y) & (W > 0)
        H += np.histogram2d(X[ok], Y[ok], bins=(TBINS, TBINS), weights=W[ok])[0]
    return H.T


def norm(H):
    vmax = H.max() if H.max() > 0 else 1.
    return LogNorm(vmax * 10**-DECADES, vmax)


def draw_fft_waterfall(axs, v, title, fig):
    """as plots.bbq_plot"""
    for ax, p in zip(axs, 'hv'):
        im = ax.pcolormesh(v[p]['freqs'], v[p]['delta'], v[p]['logA'], cmap='jet', shading='auto',
                           vmin=v['vmax'] - BBQ_DECADES, vmax=v['vmax'])
        fig.colorbar(im, ax=ax, label='log10(Amplitude + 1)')
        ax.set_title(f'{title}, Q{p.upper()}')


def draw_particle_waterfall(axs, h, title, dbins, fig):
    r = relative(h)
    for ax, p in zip(axs, 'hv'):
        f, rel = r[p]
        ok = np.isfinite(f) & (rel > 0)
        dl = np.broadcast_to(h['delta'][:, None], f.shape)
        H = np.histogram2d(f[ok], dl[ok], bins=(FBINS, dbins), weights=rel[ok])[0].T
        im = ax.pcolormesh(FBINS, dbins, H, cmap='jet', norm=norm(H))
        fig.colorbar(im, ax=ax, label='Sum of relative amplitudes')
        ax.set_title(f'{title}, Q{p.upper()}')


def draw_tune_diagram(ax, h, title, fig, model=None, main=False):
    H = pair_hist(relative(h, main))
    td = TuneDiagram(qx0=0.25, qy0=0.25, half_range=0.25, max_order=3, skew=True)
    td.plot(ax=ax, show_working_point=False)
    im = ax.pcolormesh(TBINS, TBINS, H, cmap='jet', norm=norm(H), zorder=0)
    if model is not None:
        ax.plot(model[0] % 1, model[1] % 1, 'k', lw=1.5, zorder=7)
    td.finalize(ax, legend_fontsize=8)
    ax.set_xlim(0, 0.5)
    ax.set_ylim(0, 0.5)
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label='Sum of min(relative amplitudes)', shrink=0.8)


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print('saved', path, flush=True)


def plot_case(combined, fig_dir, case, meas, b):
    d = plots.load(combined / f'{case}.npz')
    sim = plots.Simulated(d, meas.frev_hz)
    c = fft_view(sim, sim.delta, (-np.inf, np.inf))
    p = particles(combined, case)
    model = (d['opt_qx'], d['opt_qy'])
    out = fig_dir / case

    fig, axs = plt.subplots(2, 3, figsize=(22, 10), sharex=True, sharey=True)
    draw_fft_waterfall(axs[:, 0], b, f'BBQ {meas.shot}', fig)
    draw_fft_waterfall(axs[:, 1], c, case, fig)
    lo = min(p['delta'].min(), c['delta'].min(), b['delta'].min())
    draw_particle_waterfall(axs[:, 2], p, f'{case}, {p["n"]} particles', np.linspace(lo, 0, 201), fig)
    for ax in axs[:, 0]:
        ax.set_ylabel('δ')
    for ax in axs[1]:
        ax.set_xlabel('Fractional tune')
    axs[0, 0].set_xlim(0, 0.5)
    axs[0, 0].set_ylim(0, lo)
    fig.tight_layout()
    save(fig, out / 'harmonics_comparison_waterfall.png')

    fig, axs = plt.subplots(1, 4, figsize=(34, 8))
    for ax, (h, title, m, main) in zip(axs, [(b, f'BBQ {meas.shot}', None, False), (c, f'{case} centroid', model, False),
                                             (p, f'{case} particles, all lines', model, False),
                                             (p, f'{case} particles, main line', model, True)]):
        draw_tune_diagram(ax, h, title, fig, m, main)
    fig.tight_layout()
    save(fig, out / 'harmonics_comparison_tune_diagram.png')

    for h, title, name, main in [(c, f'{case} centroid: H line x V line of the same window',
                                  'harmonics_centroid_tune_diagram.png', False),
                                 (p, f'{case}: main H x main V line of each particle window ({p["n"]} particles)',
                                  'harmonics_particles_main_tune_diagram.png', True)]:
        fig, ax = plt.subplots(figsize=(9, 8))
        draw_tune_diagram(ax, h, title, fig, model, main)
        save(fig, out / name)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('combined_dir', type=Path)
    a.add_argument('fig_dir', type=Path)
    a.add_argument('--cases', nargs='*', help='file names without .npz (default: all with a _harmonics file)')
    a.add_argument('--shot', default='20250616_152320')
    args = a.parse_args()
    names = args.cases or sorted(f.stem[:-len('_harmonics')] for f in args.combined_dir.glob('*_harmonics.npz'))
    meas, b = bbq(args.shot)
    fig, ax = plt.subplots(figsize=(9, 8))
    draw_tune_diagram(ax, b, f'BBQ {args.shot}: H line x V line of the same window', fig)
    save(fig, args.fig_dir / 'bbq' / 'harmonics_bbq_tune_diagram.png')
    for case in names:
        plot_case(args.combined_dir, args.fig_dir, case, meas, b)


if __name__ == '__main__':
    main()
