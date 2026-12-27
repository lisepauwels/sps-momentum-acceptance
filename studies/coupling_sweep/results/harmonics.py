"""
Harmonics (spectral lines), of the centroid and of every turn-by-turn particle, against delta and on the tune diagram

    python harmonics.py <combined_dir> <fig_dir> [--cases ...] [--threads 16] [--plot-only]

The centroid harmonics (and the BBQ) are in harmonic_diagrams.py; the old centroid diagram
(config_plots.tune_diagram_lines_raw, tune_diagram_lines_raw_centroid.png) is no longer made (centroid() kept).

Particles (<case>_tbt.npz, 5000): windows of 243 turns every 1000 turns until the particle is lost, nafflib.harmonics (12,
Hann order 2) of the normalised X - i PX and Y - i PY (as tunes.py); all harmonics kept, |f| in [0, 0.5], amplitude
relative to the strongest harmonic of that window and plane (so every particle counts the same):
- harmonics_particles_waterfall.png: H and V, amplitude-weighted histogram of |f| against delta of the sweep, summed over
  particles, log colour;
- harmonics_particles_tune_diagram.png: every H harmonic paired with every V harmonic of the same window, weight
  min(relative amplitudes), histogrammed on the tune diagram (|f| in [0, 0.5], resonance lines to third order), log colour.
Writes <combined_dir>/<case>_harmonics.npz (per window: particle, turn, delta_sweep, freq_h, amp_h, freq_v, amp_v).
One case per process (macOS: a second fork() in one process crashes the workers).
"""
import argparse
import multiprocessing as mp
import subprocess
import sys
from pathlib import Path

import matplotlib
import nafflib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / 'helper_functions/tune_diagram_helpers'))
from tune_diagram import TuneDiagram  # noqa: E402

from phase_space import normalise, optics  # noqa: E402

WINDOW, STEP, NH = 243, 1000, 12
DATA = {}


def particle_harmonics(n):
    life = DATA['life'][n]
    c = {k: DATA[k][n, :life].astype(float) for k in ['x', 'px', 'y', 'py', 'delta']}
    z = normalise(c, DATA['opt'], DATA['beta_gamma'])
    rows = []
    for s in range(0, life - WINDOW, STEP):
        out = []
        for i in (0, 2):
            u, pu = z[i, s:s + WINDOW], z[i + 1, s:s + WINDOW]
            amp, freq = nafflib.harmonics(u - u.mean(), pu - pu.mean(), num_harmonics=NH, window_order=2, window_type='hann')
            amp, freq = np.abs(np.asarray(amp)), np.abs(np.asarray(freq))
            a, f = np.zeros(NH), np.full(NH, np.nan)
            a[:len(amp)], f[:len(freq)] = amp, freq
            out += [f, a]
        rows.append((n, s + WINDOW // 2, *out))
    return rows


def compute(combined, case, threads):
    d = np.load(combined / f'{case}.npz')
    t = np.load(combined / f'{case}_tbt.npz')
    alive = t['tbt_alive'] > 0
    DATA.clear()
    DATA.update(life=alive.sum(axis=1), opt=optics(d), beta_gamma=float(d['beta_gamma']),
                **{k: t[f'tbt_{k}'] for k in ['x', 'px', 'y', 'py', 'delta']})
    with mp.get_context('fork').Pool(threads) as pool:
        rows = [r for rr in pool.imap(particle_harmonics, range(len(alive)), chunksize=20) for r in rr]
    particle = np.array([r[0] for r in rows])
    turn = np.array([r[1] for r in rows])
    fh, ah, fv, av = (np.array([r[k] for r in rows]) for k in range(2, 6))
    np.savez(combined / f'{case}_harmonics.npz', particle=particle, turn=turn, delta_sweep=d['delta_sweep'][turn],
             freq_h=fh, amp_h=ah, freq_v=fv, amp_v=av, window=WINDOW, step=STEP)
    print(f'{case}: {len(rows)} windows of {len(alive)} particles', flush=True)


def centroid(combined, fig_dir, case):
    sys.path.insert(0, str(HERE.parents[1] / 'emittance_exchange/results'))
    import config_plots
    d = np.load(combined / f'{case}.npz')
    n0 = int(d['num_particles'])
    stop = int(np.argmax(d['n_alive'] < 0.05 * n0))
    window = 400
    starts = np.arange(0, stop - window, 100)
    bins = np.arange(0, 0.5005, 0.001)
    tune = (bins[1:] + bins[:-1]) / 2
    spectrum = {}
    for key, plane in [('sum_x', 'H'), ('sum_y', 'V')]:
        u0 = d[key] / n0 * 1e3
        spectrum[plane] = np.zeros((len(starts), len(tune)))
        for j, s in enumerate(starts):
            u = u0[s:s + window]
            amp, freq = nafflib.harmonics(u - u.mean(), None, num_harmonics=10)
            spectrum[plane][j] = np.histogram(abs(np.asarray(freq)), bins, weights=abs(np.asarray(amp)))[0]
    delta_w = d['delta_sweep'][starts + window // 2]
    out = fig_dir / case
    tmp = out / 'centroid_lines'
    tmp.mkdir(parents=True, exist_ok=True)
    # tune_diagram_lines_raw takes every second window: repeat each so that all are used (as centroid_plots.py)
    config_plots.tune_diagram_lines_raw(d, tmp, tune, np.repeat(delta_w, 2), {p: np.repeat(v, 2, axis=0) for p, v in spectrum.items()})
    (tmp / 'tune_diagram_lines_raw.png').rename(out / 'tune_diagram_lines_raw_centroid.png')
    tmp.rmdir()
    plt.close('all')
    print('saved', out / 'tune_diagram_lines_raw_centroid.png', flush=True)


def particles(combined, fig_dir, case):
    d = np.load(combined / f'{case}.npz')
    h = np.load(combined / f'{case}_harmonics.npz')
    out = fig_dir / case
    amps = {p: np.where(np.isfinite(h[f'amp_{p}']) & np.isfinite(h[f'freq_{p}']), h[f'amp_{p}'], 0.) for p in 'hv'}
    rel = {p: amps[p] / np.maximum(amps[p].max(axis=1, keepdims=True), 1e-30) for p in 'hv'}
    fbins = np.arange(0, 0.5005, 0.002)
    dbins = np.linspace(h['delta_sweep'].min(), h['delta_sweep'].max(), 201)
    fig, axs = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)
    for ax, p, title in zip(axs, 'hv', ['H', 'V']):
        f = h[f'freq_{p}']
        ok = np.isfinite(f)
        dl = np.broadcast_to(h['delta_sweep'][:, None], f.shape)
        H, _, _ = np.histogram2d(f[ok], dl[ok], bins=(fbins, dbins), weights=rel[p][ok])
        im = ax.pcolormesh(fbins, dbins, H.T, cmap='jet', norm=LogNorm(max(H.max() * 1e-4, 1e-12), H.max()))
        ax.set_title(f'{title}, {len(np.unique(h["particle"]))} particles')
        ax.set_xlabel('|f|')
        fig.colorbar(im, ax=ax, label='Sum of relative amplitudes')
    axs[0].set_ylabel('δ of the sweep')
    axs[0].set_ylim(dbins[-1], dbins[0])
    fig.suptitle(case)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / 'harmonics_particles_waterfall.png', dpi=200, bbox_inches='tight')
    plt.close(fig)
    print('saved', out / 'harmonics_particles_waterfall.png', flush=True)

    tb = np.arange(0, 0.5005, 0.0025)
    H = np.zeros((len(tb) - 1, len(tb) - 1))
    for k in range(0, len(h['turn']), 20000):
        fh, fv = h['freq_h'][k:k + 20000], h['freq_v'][k:k + 20000]
        wh, wv = rel['h'][k:k + 20000], rel['v'][k:k + 20000]
        X = np.broadcast_to(fh[:, :, None], (len(fh), NH, NH))
        Y = np.broadcast_to(fv[:, None, :], (len(fh), NH, NH))
        Wt = np.minimum(wh[:, :, None], wv[:, None, :])
        ok = np.isfinite(X) & np.isfinite(Y)
        H += np.histogram2d(X[ok], Y[ok], bins=(tb, tb), weights=Wt[ok])[0]
    fig, ax = plt.subplots(figsize=(9, 8))
    td = TuneDiagram(qx0=0.25, qy0=0.25, half_range=0.25, max_order=3, skew=True)
    td.plot(ax=ax, show_working_point=False)
    im = ax.pcolormesh(tb, tb, H.T, cmap='jet', norm=LogNorm(max(H.max() * 1e-4, 1e-12), H.max()), zorder=0)
    ax.plot(d['opt_qx'] % 1, d['opt_qy'] % 1, 'k', lw=1.5, zorder=7)
    td.finalize(ax, legend_fontsize=9)
    ax.set_xlim(0, 0.5)
    ax.set_ylim(0, 0.5)
    ax.set_title(f'{case}: H harmonic x V harmonic of the same window')
    fig.colorbar(im, ax=ax, label='Sum of min(relative amplitudes)')
    fig.savefig(out / 'harmonics_particles_tune_diagram.png', dpi=200, bbox_inches='tight')
    plt.close(fig)
    print('saved', out / 'harmonics_particles_tune_diagram.png', flush=True)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('combined_dir', type=Path)
    a.add_argument('fig_dir', type=Path)
    a.add_argument('--cases', nargs='*', help='file names without .npz (default: all with a _tbt file)')
    a.add_argument('--threads', type=int, default=16)
    a.add_argument('--plot-only', action='store_true', help='use the saved <case>_harmonics.npz')
    args = a.parse_args()
    names = args.cases or sorted(f.stem[:-4] for f in args.combined_dir.glob('*_tbt.npz'))
    if len(names) > 1:
        for case in names:
            subprocess.run([sys.executable, __file__, str(args.combined_dir), str(args.fig_dir), '--cases', case,
                            '--threads', str(args.threads)] + (['--plot-only'] if args.plot_only else []), check=True)
        return
    case = names[0]
    if not args.plot_only:
        compute(args.combined_dir, case, args.threads)
    particles(args.combined_dir, args.fig_dir, case)


if __name__ == '__main__':
    main()
