"""
Do the strongest and weakest sextupole roll sets give a different spectrum? Data from track.py.

    python analyse.py

Signal: x - i px and y - i py, normalised with beta and alpha (complex: full tune range 0-1, no folding).
Qx, Qy from nafflib; amplitude of each line from the Hann-windowed Fourier sum at that frequency.
Output: results.csv, plots/lines_Qx<Qx>.png, plots/spectra_<machine>.png
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nafflib
import numpy as np
from omc3.optics_measurements.rdt import _determine_line

HERE = Path(__file__).resolve().parent
TITLE = {"simple": "bare machine", "real": "May 2026 machine"}
START = ["start in x", "start in x and y"]
# name: (plane, a, b) = line at a Qx + b Qy
LINES = {"y: Qx": ("y", 1, 0), "y: 2Qx": ("y", 2, 0), "y: -2Qx": ("y", -2, 0), "y: -2Qy": ("y", 0, -2),
         "y: 3Qy": ("y", 0, 3), "x: Qy": ("x", 0, 1), "x: Qy-Qx": ("x", -1, 1), "x: -Qx-Qy": ("x", -1, -1)}

# RDT and plane in which it is seen; the line follows from the omc3 rule (Franchi's thesis, eqs. 3.27, 3.28):
# x: (1-j+k) Qx + (m-l) Qy,  y: (k-j) Qx + (1-l+m) Qy
RDTS = [("f2001", "x", "2Qx − Qy"), ("f0210", "y", "2Qx − Qy"), ("f0030", "y", "3Qy"), ("f0110", "y", "coupling")]


def omc_line(rdt, plane):
    """(a, b): the RDT is seen at a Qx + b Qy"""
    return _determine_line(tuple(int(c) for c in rdt[1:]), plane.upper())[:2]


def signal(d, i, j, plane):
    """Complex signal in m: |z| = betatron amplitude"""
    u, pu = d[plane][i, j], d["p" + plane][i, j]
    u, pu = u - u.mean(), pu - pu.mean()
    return u - 1j * (d["alf" + plane] * u + d["bet" + plane] * pu)


def line_at(z, q):
    w = np.hanning(len(z))
    return np.sum(w * z * np.exp(-2j * np.pi * q * np.arange(len(z)))) / w.sum()


def tune_near(z, q0):
    """Frequency of the strongest nafflib harmonic within 0.01 of q0 (nan if none among the first 15)"""
    amp, freq = nafflib.harmonics(z.real, -z.imag, num_harmonics=15)
    freq = np.asarray(freq) % 1
    ok = abs(freq - q0) < 0.01
    return freq[ok][np.argmax(np.abs(np.asarray(amp)[ok]))] if ok.any() else np.nan


rows = []
for kind in TITLE:
    for qx_name in ("20.13", "20.10"):
        d = np.load(HERE / "data" / f"{kind}_Qx{qx_name}.npz")
        for j in (0, 1):
            ref = {}
            for i, (name, scale) in enumerate(zip(d["sets"], d["scales"])):
                z = {p: signal(d, i, j, p) for p in "xy"}
                qx, qy = tune_near(z["x"], float(d["qx"]) % 1), tune_near(z["y"], float(d["qy"]) % 1)
                phx = np.angle(line_at(z["x"], qx))
                phy = np.angle(line_at(z["y"], qy)) if np.isfinite(qy) else np.nan
                row = dict(machine=kind, Qx=qx_name, start=START[j], set=str(name), scale=int(scale),
                           qx_naff=round(qx, 6), qy_naff=round(qy, 6))
                for k, (p, a, b) in LINES.items():
                    q, ph = (a * qx, a * phx) if b == 0 else (a * qx + b * qy, a * phx + b * phy)
                    c = line_at(z[p], q) * np.exp(-1j * ph) if np.isfinite(q) else np.nan
                    if i == 0:
                        ref[k] = c
                    row[f"{k} [um]"] = f"{abs(c) * 1e6:.4g}"
                    row[f"{k} change [um]"] = f"{abs(c - ref[k]) * 1e6:.4g}"
                rows.append(row)

with open(HERE / "results.csv", "w", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=rows[0])
    wr.writeheader()
    wr.writerows(rows)

(HERE / "plots").mkdir(exist_ok=True)
sets = [r["set"] for r in rows[1:7]]
for qx_name in ("20.13", "20.10"):
    fig, axes = plt.subplots(2, len(RDTS), figsize=(18, 7), sharex=True)
    for row_ax, kind in zip(axes, TITLE):
        for ax, (rdt, p, resonance) in zip(row_ax, RDTS):
            a, b = omc_line(rdt, p)
            k = next(n for n, v in LINES.items() if v == (p, a, b))
            sel = [r for r in rows if (r["machine"], r["Qx"], r["start"]) == (kind, qx_name, START[1])]
            for scale, marker in [(1, "o"), (100, "s")]:
                ax.plot(sets, [float(r[f"{k} [um]"]) for r in sel if r["scale"] == scale], marker, label=f"x{scale}")
            ax.axhline(float(sel[0][f"{k} [um]"]), color="k", ls="--", lw=1, label="without sextupole rolls")
            ax.set_ylim(0, 1.08 * ax.get_ylim()[1])
            ax.set_title(f"{TITLE[kind]}\n{resonance}: {rdt}, line ({a}, {b}) in {p}", fontsize=11)
            ax.set_ylabel(f"Amplitude in {p} [µm]")
    axes[1, 0].legend(loc="lower left")
    fig.suptitle(f"Qx = {qx_name}, start at 3σ in x and y")
    fig.tight_layout()
    fig.savefig(HERE / "plots" / f"lines_Qx{qx_name}.png", dpi=200)

# Spectra as in omc: normalised to the main line (Qx in x, Qy in y), lines labelled (a, b) = a Qx + b Qy
for kind in TITLE:
    d = np.load(HERE / "data" / f"{kind}_Qx20.13.npz")
    cases = list(zip(d["sets"], d["scales"]))
    sel = [r for r in rows if (r["machine"], r["Qx"], r["start"], r["set"]) == (kind, "20.13", START[1], "none")][0]
    qx, qy = sel["qx_naff"], sel["qy_naff"]
    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
    for ax, p in zip(axes, "xy"):
        for case, label in [(("none", 0), "without sextupole rolls"), ((sets[0], 100), f"{sets[0]} x100 (strongest)"),
                            ((sets[-1], 100), f"{sets[-1]} x100 (weakest)")]:
            z = signal(d, cases.index(case), 1, p)
            spec = abs(np.fft.fft(np.hanning(len(z)) * z))
            ax.semilogy(np.arange(len(z)) / len(z), spec / spec.max(), lw=0.9, label=label)
        main = (1, 0) if p == "x" else (0, 1)
        marks = {main: "main"} | {omc_line(rdt, q): rdt for rdt, q, _ in RDTS + [("f1001", "x", "")] if q == p}
        for (a, b), name in marks.items():
            q = (a * qx + b * qy) % 1
            ax.axvline(q, color="k", ls=":", lw=0.8)
            ax.text(q, 1.01, f"({a}, {b})\n{name}", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=8)
        ax.set_ylabel(f"Amplitude in {p} / main line")
        ax.set_ylim(1e-6, 2)
    axes[0].legend(loc="upper right")
    axes[0].set_title(f"{TITLE[kind]}, Qx = 20.13, start at 3σ in x and y", pad=30)
    axes[1].set_xlabel("Fractional tune")
    axes[1].set_xlim(0, 1)
    fig.tight_layout()
    fig.savefig(HERE / "plots" / f"spectra_{kind}.png", dpi=200)
