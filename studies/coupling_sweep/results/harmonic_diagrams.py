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
Tune diagram: raw lines, as tune_diagram_lines_raw of emittance_exchange/results/config_plots.py. Per window, the peaks of
the spectrum within 0.03 of the model Qx in H, and within 0.03 of the model Qy or Qx in V (a V line belongs to the nearer
of the two), at most the 3 strongest of each; every H line paired with every V line, colour min(A_H, A_V) / max of the
panel. BBQ: the measured points of data/bbq/tune_diagram_xi1.csv (NEG). Centroid: the bbq_comparison spectra.
Particles: per bin of 1e-4 in delta of the sweep, the |amplitude|-weighted histogram of |f| of all particle windows.
Figures in <fig_dir>/<case>/:
- harmonics_comparison_waterfall.png: rows H, V; columns BBQ, centroid (as bbq_comparison.png), particles;
- harmonics_comparison_tune_diagram.png: raw lines of the BBQ, the centroid and the particles.
"""
import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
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
        out[p] = dict(freqs=freqs, logA=logA, sp=sp, delta=to_delta(t_ms))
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


def raw_lines(tune, spec, delta, d, main=3, near=0.03, sep=0.006):
    """tune_diagram_lines_raw of emittance_exchange/results/config_plots.py on spectra spec[plane][window, tune bin]"""
    step = tune[1] - tune[0]
    rows = []
    for j in range(len(delta)):
        qx = np.interp(delta[j], d['opt_delta'], d['opt_qx']) % 1
        qy = np.interp(delta[j], d['opt_delta'], d['opt_qy']) % 1
        found = {'H': [], 'V': []}
        for plane, q, other in [('H', qx, None), ('V', qy, qx), ('V', qx, qy)]:
            z = np.convolve(spec[plane][j], np.ones(3), 'same')
            if z.max() <= 0:
                continue
            peaks, _ = find_peaks(z, height=0.005 * z.max(), distance=max(1, round(sep / step)))
            peaks = peaks[abs(tune[peaks] - q) < near]
            if other is not None:
                peaks = peaks[abs(tune[peaks] - q) < abs(tune[peaks] - other)]
            found[plane] += [(tune[i], z[i]) for i in peaks[np.argsort(z[peaks])[::-1][:main]]]
        rows += [(fx, fy, min(ax, ay)) for fx, ax in found['H'] for fy, ay in found['V']]
    return np.array(rows).reshape(-1, 3).T


def particle_spectra(h, dbins):
    """per delta bin: |amplitude|-weighted histogram of |f| of all particle windows, per particle window"""
    tune = (FBINS[1:] + FBINS[:-1]) / 2
    k = np.digitize(h['delta'], dbins) - 1
    spec = {}
    for p, plane in [('h', 'H'), ('v', 'V')]:
        f, a = h[f'freq_{p}'], np.nan_to_num(h[f'amp_{p}'])
        spec[plane] = np.zeros((len(dbins) - 1, len(tune)))
        for i in range(len(dbins) - 1):
            m = k == i
            if m.any():
                ok = np.isfinite(f[m])
                spec[plane][i] = np.histogram(abs(f[m][ok]), FBINS, weights=a[m][ok])[0] / m.sum()
    return tune, spec, (dbins[1:] + dbins[:-1]) / 2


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


def draw_tune_diagram(ax, points, title, fig, model=None):
    qx, qy, amp = points
    td = TuneDiagram(qx0=0.15, qy0=0.19, half_range=(0.16, 0.2), max_order=4, skew=True)
    td.plot(ax=ax, show_working_point=False)
    if model is not None:
        ax.plot(model[0] % 1, model[1] % 1, 'k', lw=2, zorder=7)
    order = np.argsort(amp)
    sc = ax.scatter(qx[order], qy[order], c=amp[order] / amp.max(), s=14, cmap='viridis', norm=LogNorm(1e-2, 1),
                    zorder=6, rasterized=True)
    td.finalize(ax, legend_fontsize=9)
    ax.set_xlim(-0.01, 0.25)
    ax.set_ylim(0, 0.25)
    ax.set_title(title)
    fig.colorbar(sc, ax=ax, label='min(A(Qx line), A(Qy line)) / max')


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

    csv = pd.read_csv(HERE.parents[1] / 'emittance_exchange/data/bbq/tune_diagram_xi1.csv')
    csv = csv[csv.side == 'NEG']
    centroid = raw_lines(c['h']['freqs'], {'H': c['h']['sp'], 'V': c['v']['sp']}, c['delta'], d)
    tune, spec, dmid = particle_spectra(p, np.arange(lo, 1e-4, 1e-4))
    parts = raw_lines(tune, spec, dmid, d)
    fig, axs = plt.subplots(1, 3, figsize=(24, 7.5))
    for ax, (pts, title, m) in zip(axs, [(csv[['qx', 'qy', 'amp']].to_numpy().T, 'BBQ 16 June 2025, xi_x = 1', None),
                                         (centroid, f'{case} centroid', model),
                                         (parts, f'{case}, {p["n"]} particles', model)]):
        draw_tune_diagram(ax, pts, title, fig, m)
    fig.tight_layout()
    save(fig, out / 'harmonics_comparison_tune_diagram.png')


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('combined_dir', type=Path)
    a.add_argument('fig_dir', type=Path)
    a.add_argument('--cases', nargs='*', help='file names without .npz (default: all with a _harmonics file)')
    a.add_argument('--shot', default='20250616_152320')
    args = a.parse_args()
    names = args.cases or sorted(f.stem[:-len('_harmonics')] for f in args.combined_dir.glob('*_harmonics.npz'))
    meas, b = bbq(args.shot)
    for case in names:
        plot_case(args.combined_dir, args.fig_dir, case, meas, b)


if __name__ == '__main__':
    main()
