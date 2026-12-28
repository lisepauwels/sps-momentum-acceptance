"""
Step contrast of the losses, and the surviving fraction against delta, for the cases of this study and the reference.

    python contrast.py <combined_dir> <fig_dir> [--cases qxspread_0.003] [--reference <file>] [--ref-seeds 200]

Reference: coupling_sweep/results/combined/cminus_c0.02.npz (the same machine, no Qx offset), only its jobs with seed
< --ref-seeds (default 200), so that it has the same bunches (np.random.seed(seed)) and particle count as the cases.

Prints per case: particles, lost, contrast, noise, number of bins used (see README, "Step contrast").
Writes <fig_dir>/survival.png: surviving fraction against delta of the sweep, all cases on the same axes.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
REFERENCE = HERE.parents[1] / 'coupling_sweep/results/combined/cminus_c0.02.npz'


def step_contrast(delta_sweep, at_turn, state, bin_width=0.1, smooth=7, keep=0.01):
    """Ripple of the loss rate around its running mean, and the counting noise expected for it.

    Losses per bin of delta of the sweep (bin_width, in 1e-3, from 2e-3 to 10e-3), h; running mean over `smooth` bins,
    s; bins with s > keep * all particles. Contrast = std(h / s - 1); noise = mean(1 / sqrt(s)), the relative Poisson
    fluctuation per bin, i.e. the contrast of losses without steps."""
    ds, lost = delta_sweep * 1e3, state <= 0
    dl = -ds[np.clip(at_turn[lost].astype(int), 0, len(ds) - 1)]
    h, _ = np.histogram(dl, np.arange(2, 10, bin_width))
    s = np.convolve(h, np.ones(smooth) / smooth, 'same')
    k = s > keep * len(state)
    return np.std(h[k] / s[k] - 1), np.mean(1 / np.sqrt(s[k])), int(k.sum())


def load(file, max_seed=None):
    z = np.load(file)
    d = {k: z[k] for k in ['delta_sweep', 'at_turn', 'state', 'seeds']}
    if max_seed is not None:
        n = len(d['state']) // len(d['seeds'])                 # particles per job, jobs in the order of `seeds`
        sel = np.concatenate([np.arange(i * n, (i + 1) * n) for i, s in enumerate(d['seeds']) if s < max_seed])
        for k in ['at_turn', 'state']:
            d[k] = d[k][sel]
    return d


def survival(d):
    """Surviving fraction against delta of the sweep (every turn)."""
    lost = d['state'] <= 0
    n_lost = np.bincount(np.clip(d['at_turn'][lost].astype(int), 0, len(d['delta_sweep']) - 1),
                         minlength=len(d['delta_sweep']))
    return d['delta_sweep'], 1 - np.cumsum(n_lost) / len(d['state'])


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('combined_dir', type=Path)
    a.add_argument('fig_dir', type=Path)
    a.add_argument('--cases', nargs='*', help='file names without .npz (default: all <case>.npz in combined_dir)')
    a.add_argument('--reference', type=Path, default=REFERENCE)
    a.add_argument('--ref-seeds', type=int, default=200)
    args = a.parse_args()

    cases = args.cases or sorted(f.stem for f in args.combined_dir.glob('*.npz')
                                 if not f.stem.endswith(('_tbt', '_tunes', '_harmonics')))
    data = {f'reference ({args.reference.stem}, seeds < {args.ref_seeds})': load(args.reference, args.ref_seeds)}
    data.update({c: load(args.combined_dir / f'{c}.npz') for c in cases})

    print(f"{'case':55s} {'particles':>9s} {'lost':>6s} {'contrast':>8s} {'noise':>6s} {'bins':>4s}")
    for name, d in data.items():
        c, n, k = step_contrast(d['delta_sweep'], d['at_turn'], d['state'])
        print(f"{name:55s} {len(d['state']):9d} {np.sum(d['state'] <= 0):6d} {c:8.2f} {n:6.3f} {k:4d}")

    args.fig_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, d in data.items():
        ds, f = survival(d)
        ax.plot(ds * 1e3, f, label=name)
    ax.set_xlim(0, -10)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel(r'$\delta$ of the sweep [$10^{-3}$]')
    ax.set_ylabel('surviving fraction')
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.fig_dir / 'survival.png', dpi=150)
    print(f"-> {args.fig_dir / 'survival.png'}")
