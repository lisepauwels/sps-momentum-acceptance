"""
Size of the 2Qx line in y from the data of track.py, compared with the formula (README.md).

    python analyse.py

Output: results.csv, plots/spectra.png, plots/tracking_vs_formula.png, plots/spectra_xy_marked.png
"""
import csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
CASES = [("simple", "20.13"), ("simple", "20.10"), ("real", "20.13"), ("real", "20.10")]

TITLE = {"simple": "bare machine", "real": "May 2026 machine"}


def line_at(u, q):
    """Complex amplitude [m] of the frequency q in u (Hann window, mean removed)."""
    w = np.hanning(len(u))
    return 2 * np.sum(w * (u - u.mean()) * np.exp(-2j * np.pi * q * np.arange(len(u)))) / w.sum()


def tune(u, q0):
    """Frequency of the largest line of u within 0.01 of q0."""
    q = q0
    for half, n in [(1e-2, 401), (1e-4, 81), (3e-6, 61), (1e-7, 41)]:
        f = np.linspace(q - half, q + half, n)
        q = f[np.argmax([abs(line_at(u, v)) for v in f])]
    return q


rows = []
fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True, sharey="row")
for ax, (kind, qx) in zip(axes.flat, CASES):
    d = np.load(HERE / "data" / f"{kind}_Qx{qx}.npz")
    for i, (name, scale) in enumerate(zip(d["sets"], d["scales"])):
        x, y = d["x"][i], d["y"][i]
        q = tune(x, float(d["qx"]) % 1)
        ax_m = abs(line_at(x, q))
        # phase relative to that of x: the rolls change Qx slightly, which rotates the phase over 6000 turns
        y2 = line_at(y, 2 * q) * np.exp(-2j * np.angle(line_at(x, q)))
        if i == 0:
            y2_none = y2                       # first job: no sextupole rolls
        jx = ax_m**2 / 2 / d["betx0"]          # x amplitude = sqrt(2 Jx betx)
        rows.append(dict(line=kind, Qx=qx, set=str(name), scale=int(scale), qx_tracked=round(q, 5),
                         x_amplitude_mm=round(ax_m * 1e3, 3), y_at_2Qx_um=round(abs(y2) * 1e6, 4),
                         y_at_2Qx_change_um=round(abs(y2 - y2_none) * 1e6, 4),
                         formula_um=round(d["formula_per_jx"][i] * jx * 1e6, 4),
                         formula_2QxmQy_only_um=round(d["formula_per_jx_minus"][i] * jx * 1e6, 4),
                         y_at_Qx_um=round(abs(line_at(y, q)) * 1e6, 3)))
        if name == "none" or (name == "sr41" and scale == 100):
            w = np.hanning(len(y))
            ax.semilogy(np.fft.rfftfreq(len(y)), 2 * np.abs(np.fft.rfft((y - y.mean()) * w)) / w.sum() * 1e6, lw=1,
                        label="without sextupole rolls" if name == "none" else f"with {name} x{scale}")
    ax.axvline(2 * q, color="k", ls=":", lw=1, label="2Qx")
    ax.set_title(f"{TITLE[kind]}, Qx = {qx}")
    ax.set_xlim(0.05, 0.3)
for ax in axes[1]:
    ax.set_xlabel("Fractional tune")
for ax in axes[:, 0]:
    ax.set_ylabel("Amplitude in y [µm]")
axes[0, 0].legend()
fig.tight_layout()
(HERE / "plots").mkdir(exist_ok=True)
fig.savefig(HERE / "plots" / "spectra.png", dpi=200)

with open(HERE / "results.csv", "w", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=rows[0])
    wr.writeheader()
    wr.writerows(rows)

fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharex=True, sharey=True)
for ax, kind in zip(axes, ["simple", "real"]):
    for qx, marker in [("20.13", "o"), ("20.10", "s")]:
        r = [v for v in rows if v["line"] == kind and v["Qx"] == qx and v["scale"] > 0]
        ax.loglog([v["formula_um"] for v in r], [v["y_at_2Qx_change_um"] for v in r], marker, label=f"Qx = {qx}")
    ax.loglog([0.02, 60], [0.02, 60], "k--", lw=1, label="tracking = formula")
    ax.set_title(TITLE[kind])
    ax.set_xlabel("Formula [µm]")
axes[0].set_ylabel("Tracking: change of the 2Qx line in y [µm]")
axes[0].legend()
fig.tight_layout()
fig.savefig(HERE / "plots" / "tracking_vs_formula.png", dpi=200)

# Spectra of x and y at Qx = 20.13 with the lines marked
fig, axes = plt.subplots(2, 2, figsize=(16, 8), sharex=True, sharey="row")
for col, kind in enumerate(["simple", "real"]):
    d = np.load(HERE / "data" / f"{kind}_Qx20.13.npz")
    sets = list(zip(d["sets"], d["scales"]))
    for (name, scale), label in [(("none", 0), "without sextupole rolls"), (("sr41", 100), "with sr41 x100")]:
        i = sets.index((name, scale))
        x, y = d["x"][i], d["y"][i]
        qx, qy = tune(x, float(d["qx"]) % 1), tune(y, float(d["qy"]) % 1)
        marks = {"Qx": qx, "Qy": qy, "2Qx": 2 * qx, "2Qx−Qy": 2 * qx - qy, "Qy−Qx": qy - qx,
                 "3Qy": 1 - (3 * qy) % 1}    # 3Qy = 0.54, seen at 1 - 0.54 = 0.46
        for ax, u, plane in zip(axes[:, col], [x, y], "xy"):
            w = np.hanning(len(u))
            ax.semilogy(np.fft.rfftfreq(len(u)), 2 * np.abs(np.fft.rfft((u - u.mean()) * w)) / w.sum() * 1e6, lw=1,
                        label=label)
            print(kind, label, plane, {k: f"{abs(line_at(u, q)) * 1e6:.3g} um" for k, q in marks.items()})
    for ax in axes[:, col]:
        for k, q in marks.items():
            ax.axvline(q, color="k", ls=":", lw=0.8)
            ax.text(q, 1.01, k, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=7)
    axes[0, col].set_title(f"{TITLE[kind]}, Qx = 20.13", pad=20)
    axes[1, col].set_xlabel("Fractional tune")
axes[0, 0].set_xlim(0.02, 0.5)
axes[0, 0].set_ylabel("Amplitude in x [µm]")
axes[1, 0].set_ylabel("Amplitude in y [µm]")
axes[0, 0].legend()
fig.tight_layout()
fig.savefig(HERE / "plots" / "spectra_xy_marked.png", dpi=200)
