"""
Exchange of action per particle for two sweep speeds, between the same values of delta.

    python exchange_speed.py data/<fast>.npz data/<slow>.npz [--start -1e-3] [--end -2.6e-3 -3.1e-3]

Actions in the normal modes at the delta of each particle (W matrix of twiss4d, orbit interpolated), as in analysis.ipynb.
Change = mean over the --end range of the sweep minus mean over the last 300 turns before --start. Only particles alive in both runs.
Output: plots/exchange_speed.png
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
F_RF, ETA, BETA0, DELTA0 = 200e6, 0.00179408, 0.99934547, 2.283e-4


def actions(d):
    """(mode, particle, turn) [um]"""
    g = d["opt_delta"]
    de = d["delta"]
    near = np.clip(np.rint(np.interp(de, g, np.arange(len(g)))).astype(int), 0, len(g) - 1)
    z = np.stack([d[k] - np.interp(de, g, d["opt_co"][:, i]) for i, k in enumerate(["x", "px", "y", "py"])], axis=-1)
    n = np.einsum("ntij,ntj->nti", np.linalg.inv(d["opt_W"])[near], z) * np.sqrt(d["beta_gamma"]) * 1e3
    return np.stack([(n[..., 0]**2 + n[..., 1]**2) / 2, (n[..., 2]**2 + n[..., 3]**2) / 2])


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("runs", nargs=2, type=Path)
    a.add_argument("--start", type=float, default=-1e-3)
    a.add_argument("--end", type=float, nargs=2, default=[-2.6e-3, -3.1e-3])
    args = a.parse_args()

    change, before, ok, sweeps, J_all = [], [], [], [], []
    for f in args.runs:
        d = dict(np.load(f))
        n_turns = d["alive"].shape[1]
        ds = d["delta_sweep"] if "delta_sweep" in d else DELTA0 - float(d["sweep_hz_per_turn"]) * np.arange(n_turns) / (F_RF * BETA0**2 * ETA)
        i0 = int(np.argmin(abs(ds - args.start)))
        i1, i2 = [int(np.argmin(abs(ds - e))) for e in args.end]
        for k in ("x", "px", "y", "py", "delta"):
            d[k] = d[k][:, :i2].astype(float)
        J = actions(d)
        before.append(J[:, :, i0 - 300:i0].mean(axis=2))
        change.append(J[:, :, i1:i2].mean(axis=2) - before[-1])
        ok.append(d["alive"][:, i2])
        sweeps.append(ds[:i2]); J_all.append(J)
        print(f"{f.stem}: before turn {i0 - 300}-{i0}, after turn {i1}-{i2}, {ok[-1].sum()} alive at the end of it")
    ok = ok[0] & ok[1]
    print(f"{ok.sum()} particles alive in both; same start: max |dJ before| {abs(before[0] - before[1])[:, ok].max():.3f} um")

    names = ["fast", "slow"]
    rng = np.random.default_rng(0)
    for n, dJ in zip(names, change):
        dJ = dJ[:, ok]
        inv = dJ[0] + 2 * dJ[1]
        boot = np.array([dJ[:, rng.integers(0, ok.sum(), ok.sum())].std(axis=1) for _ in range(2000)])
        print(f"{n}: rms dJx {dJ[0].std():.3f} +- {boot[:, 0].std():.3f}, rms dJy {dJ[1].std():.3f} +- {boot[:, 1].std():.3f}, "
              f"median |dJy| {np.median(abs(dJ[1])):.3f}, mean dJx {dJ[0].mean():+.3f} +- {dJ[0].std() / ok.sum()**.5:.3f}, "
              f"mean dJy {dJ[1].mean():+.3f} +- {dJ[1].std() / ok.sum()**.5:.3f}, rms d(Jx+2Jy) {inv.std():.3f}, corr {np.corrcoef(dJ)[0, 1]:+.2f}")
    ratio = [(lambda i: change[1][1, ok][i].std() / change[0][1, ok][i].std())(rng.integers(0, ok.sum(), ok.sum())) for _ in range(2000)]
    print(f"rms dJy slow/fast {change[1][1, ok].std() / change[0][1, ok].std():.2f}, 95 % {np.percentile(ratio, 2.5):.2f} to {np.percentile(ratio, 97.5):.2f}")

    fig, axes = plt.subplots(2, 2, figsize=(12, 11), sharex="row", sharey="row")
    r = np.array([-1, 1]) * max(abs(c[:, ok]).max() for c in change)
    for col, n in enumerate(names):
        ax = axes[0, col]
        ax.plot(*change[col][:, ok], "o", ms=4)
        ax.plot(r, -r / 2, "k--", lw=1, label="2Qx − Qy"); ax.plot(r, -r, "k:", lw=1, label="coupling")
        ax.set_title(n); ax.set_xlabel("ΔJx [µm]"); ax.set_ylabel("ΔJy [µm]"); ax.legend()
        ax = axes[1, col]
        m = J_all[col][:, ok].mean(axis=1)
        k = len(sweeps[col]) // 100 * 100
        x = sweeps[col][:k].reshape(-1, 100).mean(axis=1)
        for i, lab in enumerate(["εx", "εy"]):
            ax.plot(x, m[i, :k].reshape(-1, 100).mean(axis=1), label=lab)
        ax.set_xlim(DELTA0, args.end[1]); ax.set_xlabel("δ of the sweep"); ax.set_ylabel("Normalised emittance [µm]"); ax.legend()
    fig.tight_layout()
    fig.savefig(HERE / "plots/exchange_speed.png", dpi=200)
