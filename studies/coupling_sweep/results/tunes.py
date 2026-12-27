"""
Measured tunes of the turn-by-turn particles (<case>_tbt.npz: the first 5 particles of every job, 5000 per case), as
tune_diagram() of emittance_exchange/results/config_plots.py: per particle, windows of 243 turns (3 synchrotron periods)
every 200 turns until it is lost; per window and plane nafflib.harmonics of the normalised (X, PX) / (Y, PY) (12
harmonics, Hann order 2), tune = power-weighted mean of the harmonics between 0.02 and 0.35, + 20.

    python tunes.py <combined_dir> <fig_dir> [--cases ...] [--threads 16] [--plot-only]

Writes <combined_dir>/<case>_tunes.npz (particle, turn at the window centre, qx, qy, lost: the window is the last one
before the particle is lost, turn_lost) and, in <fig_dir>/<case>/:
- tune_diagram.png: every window of every particle, coloured by turn (the "bunch": a random subset of it);
- tune_diagram_loss.png: per lost particle its last window before the loss, coloured by the turn of the loss.
Grey: model tunes against delta (opt_qx, opt_qy); star: model tunes at the delta of the sweep at the first loss.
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / 'helper_functions/tune_diagram_helpers'))
from tune_diagram import TuneDiagram  # noqa: E402

from phase_space import normalise, optics  # noqa: E402

WINDOW, STEP = 243, 200
DATA = {}


def particle_tunes(n):
    life = DATA['life'][n]
    c = {k: DATA[k][n, :life].astype(float) for k in ['x', 'px', 'y', 'py', 'delta']}
    z = normalise(c, DATA['opt'], DATA['beta_gamma'])
    rows = []
    for s in range(0, life - WINDOW, STEP):
        tunes = []
        for i in (0, 2):
            u, pu = z[i, s:s + WINDOW], z[i + 1, s:s + WINDOW]
            amp, freq = nafflib.harmonics(u - u.mean(), pu - pu.mean(), num_harmonics=12, window_order=2, window_type='hann')
            power, freq = abs(np.asarray(amp))**2, np.asarray(freq)
            ok = (freq > 0.02) & (freq < 0.35)
            tunes.append(20 + power[ok] @ freq[ok] / power[ok].sum() if ok.any() else np.nan)
        rows.append((n, s + WINDOW // 2, *tunes))
    return rows


def compute(combined, case, threads):
    d = np.load(combined / f'{case}.npz')
    t = np.load(combined / f'{case}_tbt.npz')
    alive = t['tbt_alive'] > 0
    DATA.clear()
    DATA.update(life=alive.sum(axis=1), opt=optics(d), beta_gamma=float(d['beta_gamma']),
                **{k: t[f'tbt_{k}'] for k in ['x', 'px', 'y', 'py', 'delta']})
    with mp.get_context('fork').Pool(threads) as pool:
        rows = [r for rr in pool.imap(particle_tunes, range(len(alive)), chunksize=20) for r in rr]
    particle, turn, qx, qy = np.array(rows).T
    particle, turn = particle.astype(int), turn.astype(int)
    life = DATA['life']
    is_lost = life < alive.shape[1]
    last = np.r_[particle[1:] != particle[:-1], True] & is_lost[particle]      # last window of a lost particle
    np.savez(combined / f'{case}_tunes.npz', particle=particle, turn=turn, qx=qx, qy=qy, lost=last,
             turn_lost=life[particle], window=WINDOW, step=STEP)
    print(f'{case}: {len(rows)} windows, {is_lost.sum()} lost particles', flush=True)


def diagram(d, qx, qy, c, label, title, file):
    first_loss = d['delta_sweep'][int(np.min(d['at_turn'][d['state'] <= 0]))]
    fig, ax = plt.subplots(figsize=(9, 7.5))
    td = TuneDiagram(qx0=float(d['qx']), qy0=float(d['qy']), half_range=0.15, max_order=3, skew=True)
    td.plot(ax=ax, show_working_point=False)
    ax.plot(d['opt_qx'], d['opt_qy'], color='0.5', lw=2)
    order = np.argsort(c, kind='stable')
    sc = ax.scatter(qx[order], qy[order], c=c[order], s=2, cmap='plasma', zorder=6, rasterized=True)
    ax.plot(np.interp(first_loss, d['opt_delta'], d['opt_qx']), np.interp(first_loss, d['opt_delta'], d['opt_qy']), 'k*',
            ms=16, zorder=7)
    td.finalize(ax)
    ax.set_title(title)
    fig.colorbar(sc, ax=ax, label=label)
    file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(file, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print('saved', file, flush=True)


def plot(combined, fig_dir, case):
    d = np.load(combined / f'{case}.npz')
    r = np.load(combined / f'{case}_tunes.npz')
    n = len(np.unique(r['particle']))
    out = fig_dir / case
    diagram(d, r['qx'], r['qy'], r['turn'], 'Turn', f'{case}: {n} particles, windows of {int(r["window"])} turns',
            out / 'tune_diagram.png')
    m = r['lost']
    diagram(d, r['qx'][m], r['qy'][m], r['turn_lost'][m], 'Turn of the loss',
            f'{case}: last window before the loss, {m.sum()} particles', out / 'tune_diagram_loss.png')


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('combined_dir', type=Path)
    a.add_argument('fig_dir', type=Path)
    a.add_argument('--cases', nargs='*', help='file names without .npz (default: all with a _tbt file)')
    a.add_argument('--threads', type=int, default=16)
    a.add_argument('--plot-only', action='store_true', help='use the saved <case>_tunes.npz')
    args = a.parse_args()
    names = args.cases or sorted(f.stem[:-4] for f in args.combined_dir.glob('*_tbt.npz'))
    # one case per process: on macOS a second fork() in the same process makes the workers crash (objc
    # "+[NSString initialize] may have been in progress in another thread when fork() was called") and the run hangs
    if not args.plot_only:
        if len(names) > 1:
            for case in names:
                subprocess.run([sys.executable, __file__, str(args.combined_dir), str(args.fig_dir), '--cases', case,
                                '--threads', str(args.threads)], check=True)
            return
        compute(args.combined_dir, names[0], args.threads)
    for case in names:
        plot(args.combined_dir, args.fig_dir, case)


if __name__ == '__main__':
    main()
