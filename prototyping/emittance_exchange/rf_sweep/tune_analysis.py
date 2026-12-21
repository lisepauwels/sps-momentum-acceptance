"""
Spectrum of the bunch during the RF sweep with nafflib.multiparticle_harmonics: the strongest lines of every single particle, in
windows of --window turns, summed over the particles. Unlike the beam centre (BBQ), the particles do not cancel each other.

    python tune_analysis.py [--run xix1_xiy0.35] [--cases sr41_x1_DPneg sr41_x100_DPneg] [--window 400] [--step 50] [--harmonics 10]

Signal of a particle: closed orbit at its delta subtracted, x and px (y and py) normalised with beta and alpha at its delta. Plain x
and y, not the normal modes, so that the coupling lines stay visible. Only particles alive during the whole window.
Output: plots/<run>/bunch_spectrum.png (against delta), bunch_spectrum_1d.png (three moments) and tune_diagram_lines.png: as
tune_diagram_xi1_main.png of the BBQ framework, every Qx line in H with every line in V (Qy, and Qx through coupling) of the same
window, colour = the weaker of the two amplitudes / the strongest in the panel. Left: the measured lines (NEG, xi_x = 1).
A line: local maximum of the spectrum of the bunch; per window the --main strongest ones within 0.03 of the model Qx in H, Qy in V
and Qx in V (at least 0.5 % of the strongest line of the plane). One window every 200 turns.
"""
import argparse
import multiprocessing as mp
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nafflib
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm
from scipy.signal import find_peaks

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "helper_functions/tune_diagram_helpers"))
from tune_diagram import TuneDiagram  # noqa: E402

MEASURED = HERE.parents[4] / "data/bpms/figures/20250616/chroma_scan/bbq/rf_sweep/tables/tune_diagram_xi1.csv"
F_RF, ETA, BETA0, DELTA0 = 200e6, 0.00179408, 0.99934547, 2.283e-4
BINS = np.arange(0, 0.5005, 0.001)


def sweep_delta(d, turn):
    """delta of the sweep at a turn: from the file, or constant speed for the older files"""
    if "delta_sweep" in d:
        return np.interp(turn, np.arange(len(d["delta_sweep"])), d["delta_sweep"])
    return DELTA0 - float(d["sweep_hz_per_turn"]) * turn / (F_RF * BETA0**2 * ETA)


def trim_optics(d):
    """Keep the model optics up to the first gap in the delta grid on each side of 0 (no stable optics beyond)"""
    g = d["opt_delta"]
    i0 = int(np.argmin(abs(g)))
    gaps = np.flatnonzero(np.diff(g) > 3e-4)
    lo = max([i + 1 for i in gaps if i < i0], default=0)
    hi = min([i + 1 for i in gaps if i >= i0], default=len(g))
    for k in ("opt_delta", "opt_qx", "opt_qy", "opt_co", "opt_W"):
        d[k] = d[k][lo:hi]


def raw(d, sel, turns):
    """x and y as the monitor sees them, only the mean of the window removed (real signals, as for the BBQ)"""
    out = {}
    for plane, q in (("H", "x"), ("V", "y")):
        u = d[q][sel, turns].astype(float)
        out[plane] = (u - u.mean(axis=1, keepdims=True), None)
    return out


def normalised(d, sel, turns):
    """x - orbit and px - orbit, normalised with beta, alpha at the delta of the particle: {plane: (X, P)}, (particle, turn)"""
    grid, W, co = d["opt_delta"], d["opt_W"], d["opt_co"]
    de = d["delta"][sel, turns].astype(float)
    out = {}
    for plane, (q, p), i in (("H", ("x", "px"), 0), ("V", ("y", "py"), 2)):
        beta = W[:, i, i]**2 + W[:, i, i + 1]**2
        alpha = -(W[:, i, i] * W[:, i + 1, i] + W[:, i, i + 1] * W[:, i + 1, i + 1])
        b, a = np.interp(de, grid, beta), np.interp(de, grid, alpha)
        u = d[q][sel, turns] - np.interp(de, grid, co[:, i])
        pu = d[p][sel, turns] - np.interp(de, grid, co[:, i + 1])
        out[plane] = (u / np.sqrt(b), (a * u + b * pu) / np.sqrt(b))
    return out


def bunch_spectrum(d, args):
    """delta of the windows, {plane: mean line amplitude per particle in each tune bin (window, bin)}"""
    starts = np.arange(0, d["alive"].shape[1] - args.window, args.step)
    starts = starts[d["alive"][:, starts + args.window - 1].sum(axis=0) >= 5]
    spec = {p: np.zeros((len(starts), len(BINS) - 1)) for p in "HV"}
    for j, s in enumerate(starts):
        sel = np.flatnonzero(d["alive"][:, s + args.window - 1])
        for plane, (u, pu) in (raw if args.raw else normalised)(d, sel, slice(s, s + args.window)).items():
            amp, freq = nafflib.multiparticle_harmonics(u, pu, num_harmonics=args.harmonics)
            freq = abs(freq) if args.raw else freq
            spec[plane][j] = np.histogram(freq.ravel(), BINS, weights=abs(amp).ravel())[0] / len(sel) * (1e3 if args.raw else np.sqrt(d["beta_gamma"]) * 1e3)
    delta = sweep_delta(d, starts + args.window / 2)
    return delta, spec


def line_pairs(d, delta, spec, main):
    """(Qx line in H, line in V, weaker amplitude) of every window"""
    mid = (BINS[1:] + BINS[:-1]) / 2
    rows = []
    for j, de in enumerate(delta):
        qx, qy = (np.interp(de, d["opt_delta"], d[q]) % 1 for q in ("opt_qx", "opt_qy"))
        found = {"H": [], "V": []}
        for plane, q in (("H", qx), ("V", qy), ("V", qx)):
            z = np.convolve(spec[plane][j], np.ones(3), "same")          # a line can be split over neighbouring bins
            peaks, _ = find_peaks(z, height=0.005 * z.max(), distance=6)
            peaks = peaks[abs(mid[peaks] - q) < 0.03]
            if plane == "V":                                             # a line belongs to the nearest of Qx and Qy
                other = qx + qy - q
                peaks = peaks[abs(mid[peaks] - q) < abs(mid[peaks] - other)]
            found[plane] += [(mid[i], z[i]) for i in peaks[np.argsort(z[peaks])[::-1][:main]]]
        rows += [(fx, fy, min(ax, ay)) for fx, ax in found["H"] for fy, ay in found["V"]]
    return np.array(rows).T


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--run", default="xix1_xiy0.35")
    a.add_argument("--cases", nargs=2, default=["sr41_x1_DPneg", "sr41_x100_DPneg"], help="files data/<case>_<run>.npz, or <label>=<file name without .npz>; --run is then only the plot folder")
    a.add_argument("--raw", action="store_true", help="x and y as measured: no orbit subtraction, no normalisation, no px")
    a.add_argument("--window", type=int, default=400)
    a.add_argument("--step", type=int, default=50)
    a.add_argument("--harmonics", type=int, default=10)
    a.add_argument("--main", type=int, default=3)
    args = a.parse_args()
    plots = HERE / "plots" / args.run
    plots.mkdir(parents=True, exist_ok=True)
    both_planes = any("DPpos" in k for k in args.cases) and any("DPneg" in k for k in args.cases)
    data = {}
    for k in args.cases:
        label, _, stem = k.partition("=")
        data[label] = dict(np.load(HERE / "data" / f"{stem or f'{k}_{args.run}'}.npz"))
    for d in data.values():
        trim_optics(d)
    unit, suffix = ("mm", "_raw") if args.raw else ("√µm", "")
    with mp.Pool(2) as pool:
        res = dict(zip(data, pool.starmap(bunch_spectrum, [(d, args) for d in data.values()])))
    mid = (BINS[1:] + BINS[:-1]) / 2

    fig, axes = plt.subplots(2, 2, figsize=(15, 10), sharex=True, sharey="col")
    for col, (k, (delta, spec)) in enumerate(res.items()):
        lost = int(np.argmin(data[k]["alive"].all(axis=0)))
        first = sweep_delta(data[k], lost)
        for ax, plane in zip(axes[:, col], "HV"):
            z = np.log10(spec[plane] + 1e-6)
            im = ax.pcolormesh(mid, delta, z, cmap="jet", shading="nearest", vmin=z.max() - 2.5, vmax=z.max())
            ax.axhline(first, color="w", ls="--", lw=1.2)
            fig.colorbar(im, ax=ax, label=f"log10(Amplitude [{unit}])")
            ax.set_title(f"{k}, Q{plane}")
            ax.set_ylim(delta[0], delta[-1])
    axes[0, 0].set_xlim(0, 0.35)
    for ax in axes[:, 0]:
        ax.set_ylabel("δ of the sweep")
    for ax in axes[1]:
        ax.set_xlabel("Fractional tune")
    fig.tight_layout()
    fig.savefig(plots / f"bunch_spectrum{suffix}.png", dpi=200)

    fig, axes = plt.subplots(2, 3, figsize=(16, 8), sharex=True, sharey=True)
    for col, target in enumerate((0, -1.5e-3, -2.4e-3)):
        for k, (delta, spec) in res.items():
            j = int(np.argmin(abs(abs(delta) - abs(target))))
            for ax, plane in zip(axes[:, col], "HV"):
                ax.semilogy(mid, np.where(spec[plane][j] > 0, spec[plane][j], np.nan), ".-", ms=3, lw=0.8, label=k)
                ax.set_title(f"Q{plane}, |δ| = {abs(target):.1e}")
    axes[0, 0].legend()
    axes[0, 0].set_xlim(0, 0.35)
    for ax in axes[:, 0]:
        ax.set_ylabel(f"Amplitude [{unit}]")
    for ax in axes[1]:
        ax.set_xlabel("Fractional tune")
    fig.tight_layout()
    fig.savefig(plots / f"bunch_spectrum_1d{suffix}.png", dpi=200)

    meas = pd.read_csv(MEASURED)
    if not both_planes:
        meas = meas[meas.side == "NEG"]
    every = max(1, 200 // args.step)
    lines = {k: line_pairs(data[k], res[k][0][::every], {p: v[::every] for p, v in res[k][1].items()}, args.main) for k in data}
    # panel: [(qx, qy, amplitude, marker)]; both sweeps of the same machine go in one panel
    panels = {"BBQ 16 June 2025, xi_x = 1": [(g.qx.to_numpy(), g.qy.to_numpy(), g.amp.to_numpy(), "o" if side == "NEG" else "^")
                                             for side, g in meas.groupby("side")]}
    if both_planes:
        panels[f"simulation {args.run}"] = [(*lines[k], "^" if "DPpos" in k else "o") for k in data]
    else:
        panels |= {k: [(*lines[k], "o")] for k in data}
    fig, axes = plt.subplots(1, len(panels), figsize=(8 * len(panels), 8.5))
    for ax, (title, sets) in zip(axes, panels.items()):
        td = TuneDiagram(qx0=0.15, qy0=0.19, half_range=(0.16, 0.2), max_order=4, skew=True)
        td.plot(ax=ax, show_working_point=False)
        if title != next(iter(panels)):
            for k in (data if both_planes else [title]):
                d, de = data[k], res[k][0]
                ok = (d["opt_delta"] >= min(de.min(), DELTA0)) & (d["opt_delta"] <= max(de.max(), DELTA0))
                ax.plot(d["opt_qx"][ok] % 1, d["opt_qy"][ok] % 1, "k", lw=2, zorder=7)
        top = max(s[2].max() for s in sets)
        for qx, qy, amp, marker in sets:
            order = np.argsort(amp)
            sc = ax.scatter(qx[order], qy[order], c=(amp / top)[order], s=14, cmap="viridis", norm=LogNorm(1e-2, 1), marker=marker, zorder=6)
        td.finalize(ax, legend_fontsize=9)
        ax.set_xlim(-0.01, 0.31 if both_planes else 0.25)
        ax.set_ylim(0, 0.37 if both_planes else 0.25)
        ax.set_title(title)
        fig.colorbar(sc, ax=ax, label="min(A(Qx line), A(Qy line)) / max")
    fig.tight_layout()
    fig.savefig(plots / f"tune_diagram_lines{suffix}.png", dpi=200)
