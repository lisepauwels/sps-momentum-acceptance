"""
Two presentation figures of the 16 June 2025 chroma scan (xi = 0.5 / 0.7 / 1.0), same size, axes and
legend positions, to be shown one after the other:

    Figures/presentation/md_mean.png              MD only: mean of the shots per xi, +- 1 std band
    Figures/presentation/md_mean_vs_no_errors.png MD mean light and dashed, simulation without errors on top

MD: ../orbit_intensity_scans/results/md_20250616_intensity_vs_delta.json (BCT, method of
momentum_acceptance.ipynb), debunched shots left out, each shot from injection on, mean on a common |delta|
grid from 0.2e-3 (drops the injection dip at delta = 0). Simulation: combined_linear_<xi>.json.gzip of this
study (model without errors), loaded with generate_figures.load_study_results.

    python plot_presentation_md_vs_no_errors.py      (xcoll env)
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

import generate_figures as gf  # noqa: E402

HERE = Path(__file__).resolve().parent
MD_FILE = HERE.parent / "orbit_intensity_scans" / "results" / "md_20250616_intensity_vs_delta.json"
OUT = HERE / "Figures" / "presentation"
XIS = (0.5, 0.7, 1.0)
COLOURS = {0.5: "#1f5fbf", 0.7: "#2e8b3d", 1.0: "#d0342c"}
FIGSIZE, XLIM, YLIM, FONTSIZE = (10, 6), (-10.5, 10.5), (-0.02, 1.06), 16
LEGEND_X = 0.555     # both legends inside the plateau (empty in both figures), at the same place
MD_LABEL = "MD 16 Jun 2025"


def md_mean(xi, plane, n=800):
    """delta (signed), mean, std of the non-debunched shots, on a common |delta| grid"""
    shots = [s for s in json.loads(MD_FILE.read_text())["curves"][plane][str(xi)] if not s["debunched"]]
    curves = []
    for s in shots:
        v, d = np.asarray(s["norm_intensity"]), np.abs(s["delta"])
        i0 = int(np.argmax(v > 0.5))                 # from injection on
        d, v = d[i0:], v[i0:]
        o = np.argsort(d, kind="stable")
        curves.append((d[o], v[o]))
    grid = np.linspace(0.2e-3, min(d.max() for d, _ in curves), n)
    vals = np.array([np.interp(grid, d, v) for d, v in curves])
    sign = 1 if plane == "DPpos" else -1
    return sign * grid, vals.mean(0), vals.std(0), len(shots)


def frame(md_handles, extra_handles=()):
    fig, ax = plt.subplots(figsize=FIGSIZE)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_xlim(*XLIM)
    ax.set_ylim(*YLIM)
    ax.set_xlabel(r"$\delta$ [$10^{-3}$]", fontsize=FONTSIZE)
    ax.set_ylabel("Normalised intensity", fontsize=FONTSIZE)
    ax.tick_params(labelsize=FONTSIZE - 2)
    ax.grid(alpha=0.25)
    chroma = ax.legend(handles=[Line2D([0], [0], color=COLOURS[xi], lw=3) for xi in XIS],
                       labels=[f"{xi}" for xi in XIS], title=r"Chromaticity $\xi$", loc="upper center",
                       bbox_to_anchor=(LEGEND_X, 0.40), ncol=3, frameon=False, fontsize=FONTSIZE - 2,
                       title_fontsize=FONTSIZE - 2, handlelength=1.8, columnspacing=1.2)
    ax.add_artist(chroma)
    handles = list(md_handles) + list(extra_handles)
    ax.legend([h for h, _ in handles], [lab for _, lab in handles], loc="upper center",
              bbox_to_anchor=(LEGEND_X, 0.66), frameon=False, fontsize=FONTSIZE - 2, handlelength=2.6)
    return fig, ax


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    md = {(xi, p): md_mean(xi, p) for xi in XIS for p in ("DPneg", "DPpos")}
    n_shots = {xi: md[(xi, "DPneg")][3] + md[(xi, "DPpos")][3] for xi in XIS}
    sim = gf.load_study_results(gf.STUDY_RESULTS)["linear"]

    # 1: MD mean +- 1 std
    md_h = [((Patch(color="0.5", alpha=0.2, lw=0), Line2D([0], [0], color="0.25", lw=2.2)),
             rf"{MD_LABEL} (mean $\pm$ 1$\sigma$)")]
    fig, ax = frame(md_h)
    for (xi, p), (d, m, sd, _) in md.items():
        ax.fill_between(d * 1e3, m - sd, m + sd, color=COLOURS[xi], alpha=0.18, lw=0)
        ax.plot(d * 1e3, m, color=COLOURS[xi], lw=2.2)
    fig.tight_layout()
    fig.savefig(OUT / "md_mean.png", dpi=300)
    plt.close(fig)

    # 2: MD mean light and dashed, simulation without errors on top
    md_h = [(Line2D([0], [0], color="0.25", lw=2, ls="--", alpha=0.45), f"{MD_LABEL} (mean)")]
    sim_h = [(Line2D([0], [0], color="0.25", lw=2.6), "Simulation, no errors")]
    fig, ax = frame(md_h, sim_h)
    for (xi, p), (d, m, sd, _) in md.items():
        ax.plot(d * 1e3, m, color=COLOURS[xi], lw=2, ls="--", alpha=0.45)
    for xi in XIS:
        if xi not in sim:
            print(f"no simulation for xi = {xi}")
            continue
        for p, c in sim[xi].items():
            ax.plot(np.asarray(c["deltas"]) * 1e3, c["values"], color=COLOURS[xi], lw=2.6)
    fig.tight_layout()
    fig.savefig(OUT / "md_mean_vs_no_errors.png", dpi=300)
    plt.close(fig)
    print("MD shots per xi (both sides):", n_shots, "->", OUT)


if __name__ == "__main__":
    main()
