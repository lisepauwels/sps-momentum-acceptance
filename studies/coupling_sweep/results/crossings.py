"""
Where the bunch crosses resonances during the sweep, next to the losses, in <fig_dir>/<case>/crossings.png

    python crossings.py <combined_dir> <fig_dir> [--cases ...]

Bunch tune: median of the measured particle tunes (tunes.py, <case>_tunes.npz) per 1e-4 of delta of the sweep (the
delta_sweep at the window centre), fractional part. Its Qs: median of the particles' own Qs (peak of the spectrum of zeta,
turns 0-16384, as analysis/loss_sidebands.py). Crossings, where the median tune changes side:
- betatron resonances a Qx + b Qy = n, |a| + |b| <= 3 (solid: normal, b even; dashed: skew, b odd);
- integer sidebands Qx - m Qs = 0 (mod 1), m = 1..8 (dotted).
Panels (delta of the sweep on the vertical axis, shared): H and V waterfall of the particles' harmonics (harmonics.py,
<case>_harmonics.npz), losses of all particles per 5e-5 of delta with the surviving fraction. The crossings are drawn
across all three panels and named on the right. The crossings use the median Qs; the particles lost in each burst
have their own Qs (lower at large synchrotron amplitude), so
- loss_sidebands.png: per lost turn-by-turn particle, delta of the sweep at the loss against r = (Qx - 20) / Qs with its
  measured Qx in the last window before the loss and its own Qs (left), or the median Qs (middle); right: histogram of r.
  Losses on the sidebands Qx - m Qs = 20 give bands at whole r.
"""
import argparse
import itertools
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402

PAD = 2**18
f_pad = np.fft.rfftfreq(PAD)
band = (f_pad > 0.004) & (f_pad < 0.02)


def qs_of(z):
    z = z - z.mean()
    a = np.abs(np.fft.rfft(z * np.hanning(len(z)), n=PAD))
    i = np.flatnonzero(band)[np.argmax(a[band])]
    y0, y1, y2 = a[i - 1:i + 2]
    return f_pad[i] + 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2) * (f_pad[1] - f_pad[0])


def bunch_tune(d, tu):
    ds = d['delta_sweep'][tu['turn']]
    edges = np.arange(ds.min(), ds.max() + 1e-4, 1e-4)
    k = np.digitize(ds, edges)
    rows = []
    for i in np.unique(k):
        m = k == i
        if m.sum() >= 50:
            rows.append((np.median(ds[m]), np.nanmedian(tu['qx'][m] % 1), np.nanmedian(tu['qy'][m] % 1)))
    return np.array(rows).T          # delta (increasing), qx, qy


def crossings(delta, qx, qy, qs):
    out = []
    for a, b in {(a, b) if (a, b) > (-a, -b) else (-a, -b) for a, b in itertools.product(range(-3, 4), repeat=2)
                 if 0 < abs(a) + abs(b) <= 3}:
        v = a * qx + b * qy
        for n in range(int(np.floor(v.min())), int(np.ceil(v.max())) + 1):
            s = np.sign(v - n)
            for i in np.flatnonzero(s[1:] * s[:-1] < 0):
                dl = np.interp(n, [v[i], v[i + 1]], [delta[i], delta[i + 1]]) if v[i + 1] > v[i] else \
                    np.interp(n, [v[i + 1], v[i]], [delta[i + 1], delta[i]])
                out.append((dl, f'{a}Qx{b:+d}Qy={n}'.replace('1Qx', 'Qx').replace('+1Qy', '+Qy').replace('-1Qy', '-Qy'),
                            '-' if b % 2 == 0 else '--', 'C2' if abs(a) + abs(b) == 3 else 'C0'))
    for m in range(1, 9):
        v = qx - m * qs
        s = np.sign(v)
        for i in np.flatnonzero(s[1:] * s[:-1] < 0):
            dl = np.interp(0, sorted([v[i], v[i + 1]]), [delta[i], delta[i + 1]] if v[i] < v[i + 1] else [delta[i + 1], delta[i]])
            out.append((dl, f'Qx-{m}Qs=0', ':', 'C3'))
    return sorted(out)


def plot(combined, fig_dir, case):
    d = np.load(combined / f'{case}.npz')
    tu = np.load(combined / f'{case}_tunes.npz')
    h = np.load(combined / f'{case}_harmonics.npz')
    t = np.load(combined / f'{case}_tbt.npz')
    qs_all = np.array([qs_of(z[:16384]) for z in t['tbt_zeta']])
    qs = float(np.median(qs_all))
    delta, qx, qy = bunch_tune(d, tu)
    cr = crossings(delta, qx, qy, qs)

    n0 = int(d['num_particles'])
    lost = d['state'] <= 0
    ds = d['delta_sweep']
    lo = ds[d['at_turn'][lost]].min() - 2e-4
    dbins = np.arange(lo, 2e-4, 5e-5)
    loss, _ = np.histogram(ds[d['at_turn'][lost]], bins=dbins)

    fig, axs = plt.subplots(1, 3, figsize=(20, 9), sharey=True, gridspec_kw=dict(width_ratios=[1, 1, 0.8]))
    fbins = np.arange(0, 0.5005, 0.002)
    hb = np.linspace(lo, 2e-4, 241)
    for ax, p, title in zip(axs, 'hv', ['H', 'V']):
        a = np.where(np.isfinite(h[f'amp_{p}']) & np.isfinite(h[f'freq_{p}']), h[f'amp_{p}'], 0.)
        rel = a / np.maximum(a.max(axis=1, keepdims=True), 1e-300)
        f = h[f'freq_{p}']
        ok = np.isfinite(f)
        dl = np.broadcast_to(h['delta_sweep'][:, None], f.shape)
        H, _, _ = np.histogram2d(f[ok], dl[ok], bins=(fbins, hb), weights=rel[ok])
        im = ax.pcolormesh(fbins, hb, H.T, cmap='jet', norm=LogNorm(max(H.max() * 1e-4, 1e-12), H.max()))
        ax.set_title(f'{title}: harmonics of {len(np.unique(h["particle"]))} particles')
        ax.set_xlabel('|f|')
        fig.colorbar(im, ax=ax, label='Sum of relative amplitudes', pad=0.01)
    ax = axs[2]
    ax.barh(dbins[:-1], loss, height=np.diff(dbins), align='edge', color='0.4', label='lost per 5e-5')
    ax.set_xlabel('Particles lost per 5e-5 of δ')
    tw = ax.twiny()
    tw.plot(d['n_alive'] / n0, ds, 'k', lw=1.5)
    tw.set_xlabel('Surviving fraction')
    tw.set_xlim(0, 1.05)
    for dl, name, ls, c in cr:
        if lo < dl < 2e-4:
            for a_ in axs:
                a_.axhline(dl, color=c, ls=ls, lw=1.2)
            ax.text(1.02, dl, name, transform=ax.get_yaxis_transform(), color=c, fontsize=8, va='center')
    axs[0].set_ylabel('δ of the sweep')
    axs[0].set_ylim(lo, 2e-4)
    axs[0].invert_yaxis()
    fig.suptitle(f'{case}: crossings of the bunch (median measured tunes, Qs {qs:.4f})')
    out = fig_dir / case
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / 'crossings.png', dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f'{case}: Qs {qs:.4f}; crossings ' + ', '.join(f'{n} at {dl * 1e3:.2f}e-3' for dl, n, _, _ in cr if lo < dl < 2e-4))
    print('saved', out / 'crossings.png', flush=True)

    m = tu['lost'] & np.isfinite(tu['qx'])
    qx_l = tu['qx'][m] - 20
    dl = ds[np.minimum(tu['turn_lost'][m], len(ds) - 1)]
    r_own, r_med = qx_l / qs_all[tu['particle'][m]], qx_l / qs
    fig, axs = plt.subplots(1, 3, figsize=(17, 6), gridspec_kw=dict(width_ratios=[1, 1, 0.8]))
    for ax, r, title in [(axs[0], r_own, 'own Qs'), (axs[1], r_med, f'median Qs {qs:.4f}')]:
        ax.plot(r, dl, '.', ms=2, alpha=0.5)
        ax.set_xlabel(f'(Qx - 20) / Qs, {title}')
        ax.set_xlim(0, 9)
        ax.set_ylim(dl.max() + 2e-4, dl.min() - 2e-4)
        for k in range(1, 9):
            ax.axvline(k, color='0.7', lw=0.8, zorder=0)
    axs[0].set_ylabel('δ of the sweep at the loss')
    axs[1].sharey(axs[0])
    b = np.arange(0, 9.001, 0.05)
    axs[2].hist(r_own, bins=b, histtype='step', lw=1.5, label='own Qs')
    axs[2].hist(r_med, bins=b, histtype='step', lw=1.5, label='median Qs')
    axs[2].set_xlabel('(Qx - 20) / Qs at the loss')
    axs[2].set_ylabel('Lost particles per 0.05')
    axs[2].legend()
    fig.suptitle(f'{case}: {m.sum()} lost turn-by-turn particles, measured Qx in the last window before the loss')
    fig.savefig(out / 'loss_sidebands.png', dpi=200, bbox_inches='tight')
    plt.close(fig)
    print('saved', out / 'loss_sidebands.png', flush=True)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('combined_dir', type=Path)
    a.add_argument('fig_dir', type=Path)
    a.add_argument('--cases', nargs='*', default=['cminus_qr1', 'cminus_c0.02', 'cminus_c0.03'])
    args = a.parse_args()
    for case in args.cases:
        plot(args.combined_dir, args.fig_dir, case)


if __name__ == '__main__':
    main()
