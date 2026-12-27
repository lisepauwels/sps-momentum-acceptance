"""
Phase space of the turn-by-turn particles (<case>_tbt.npz: 5 per job, 5000 per case), coloured by turn (plasma)

    python phase_space.py <combined_dir> <fig_dir> [--cases ...]

As emittance_exchange/results/config_plots.py (phase_spaces), in <fig_dir>/<case>/:
- phase_space_particle.png: the particle that lives longest while staying in the bucket (|zeta| < half an RF wavelength
  all its life), every turn;
- phase_space_particle_unbunched.png: the particle that lives longest of those that leave the bucket, every turn (they
  keep their delta while the bucket moves on: all survivors at the end of the sweep are such particles);
- phase_space_bunch.png: all turn-by-turn particles (a subset of the bunch), every 100 turns, until they are lost; the
  zeta panel shows the bucket only (|zeta| < half an RF wavelength).

Panels: normalised X-PX and Y-PY [sqrt(um)] (as script.py: orbit at the particle's own delta subtracted, W^-1 of the
nearest delta, times sqrt(beta gamma); only turns where the particle's delta is within the optics connected to delta = 0),
and zeta against delta - delta_sweep (RFSweep keeps the bucket at zeta = 0 with a time delay and moves its delta with the
sweep, so delta_sweep of the turn is the bucket centre).
"""
import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

EVERY = 100
HALF_BUCKET = 299792458 / 200e6 / 2        # m


def optics(d):
    """Orbit and W^-1 at the monitor, only the deltas connected to delta = 0 (as script.py)"""
    od, co, W = d['opt_delta'], d['opt_co'], d['opt_W']
    i0 = np.argmin(abs(od))
    gaps = np.flatnonzero(np.diff(od) > 3e-4)
    first = max([i + 1 for i in gaps if i < i0], default=0)
    last = min([i + 1 for i in gaps if i >= i0], default=len(od))
    return od[first:last], co[first:last], np.linalg.inv(W[first:last])


def normalise(c, opt, beta_gamma):
    """c: dict of arrays of the same shape -> X, PX, Y, PY [sqrt(um)]"""
    od, co, Winv = opt
    dl = c['delta']
    z = np.array([c[k] - np.interp(dl, od, co[:, i]) for i, k in enumerate(['x', 'px', 'y', 'py'])])
    nearest = abs(od.reshape((-1,) + (1,) * dl.ndim) - dl[None]).argmin(axis=0)
    return np.einsum('...ab,b...->a...', Winv[nearest], z) * np.sqrt(beta_gamma) * 1e3


def load(combined, case):
    d = np.load(combined / f'{case}.npz')
    t = np.load(combined / f'{case}_tbt.npz')
    alive = t['tbt_alive'] > 0
    lifetime = alive.sum(axis=1)
    zeta = t['tbt_zeta']
    leaves = ((np.abs(zeta) > HALF_BUCKET) & alive).any(axis=1)
    del zeta
    n = int(np.argmax(np.where(leaves, -1, lifetime)))
    m = int(np.argmax(np.where(leaves, lifetime, -1))) if leaves.any() else None
    sel = np.arange(0, alive.shape[1], EVERY)
    coords = {}
    for k in ['x', 'px', 'y', 'py', 'zeta', 'delta']:
        a = t[f'tbt_{k}']
        coords[k] = (a[n, :lifetime[n]].copy(), a[:, sel].copy()) + ((a[m, :lifetime[m]].copy(),) if m is not None else ())
        del a
    opt = optics(d)
    ds = d['delta_sweep']
    out = {}
    cases = {'particle': (0, np.arange(lifetime[n]), np.ones(lifetime[n], bool)), 'bunch': (1, sel, alive[:, sel])}
    if m is not None:
        cases['particle_unbunched'] = (2, np.arange(lifetime[m]), np.ones(lifetime[m], bool))
    for which, (i, turns, live) in cases.items():
        c = {k: v[i] for k, v in coords.items()}
        ok = live & (c['delta'] >= opt[0][0]) & (c['delta'] <= opt[0][-1])
        N = normalise(c, opt, float(d['beta_gamma']))
        turn = np.broadcast_to(turns, c['delta'].shape)
        order = np.argsort(turn[ok], kind='stable')
        out[which] = dict(X=N[0][ok][order], PX=N[1][ok][order], Y=N[2][ok][order], PY=N[3][ok][order],
                          zeta=c['zeta'][live][np.argsort(turn[live], kind='stable')],
                          ddelta=(c['delta'] - ds[turn])[live][np.argsort(turn[live], kind='stable')],
                          turn=turn[ok][order], turn_long=np.sort(turn[live], kind='stable'))
    per_job = len(alive) // len(t['seeds'])
    out['particle']['title'] = f'particle {n} (seed {int(t["seeds"][n // per_job])}), in the bucket'
    if m is not None:
        out['particle_unbunched']['title'] = f'particle {m} (seed {int(t["seeds"][m // per_job])}), leaves the bucket'
    out['bunch']['title'] = f'{len(alive)} particles, every {EVERY} turns'
    out['bunch']['bucket_only'] = True
    return out


def figure(p, name, file):
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.5))
    for ax, (u, v, tk, xl, yl) in zip(axes, [('X', 'PX', 'turn', 'X [√µm]', 'PX [√µm]'),
                                             ('Y', 'PY', 'turn', 'Y [√µm]', 'PY [√µm]'),
                                             ('zeta', 'ddelta', 'turn_long', 'ζ [m]', 'δ − δ$_{sweep}$')]):
        sc = ax.scatter(p[u], p[v], c=p[tk], s=1, cmap='plasma', rasterized=True)
        if u != 'zeta':
            ax.set_aspect('equal')
        elif p.get('bucket_only'):
            inside = np.abs(p['zeta']) < HALF_BUCKET
            ax.set_xlim(-HALF_BUCKET, HALF_BUCKET)
            ax.set_ylim(*(np.array([-1.05, 1.05]) * np.abs(p['ddelta'][inside]).max()))
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.set_title(p['title'])
        fig.colorbar(sc, ax=ax, label='Turn')
    fig.suptitle(name)
    fig.tight_layout()
    file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(file, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print('saved', file, flush=True)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('combined_dir', type=Path)
    a.add_argument('fig_dir', type=Path)
    a.add_argument('--cases', nargs='*', help='file names without .npz (default: all with a _tbt file)')
    args = a.parse_args()
    names = args.cases or sorted(f.stem[:-4] for f in args.combined_dir.glob('*_tbt.npz'))
    for n in names:
        out = load(args.combined_dir, n)
        for which in out:
            figure(out[which], n, args.fig_dir / n / f'phase_space_{which}.png')


if __name__ == '__main__':
    main()
