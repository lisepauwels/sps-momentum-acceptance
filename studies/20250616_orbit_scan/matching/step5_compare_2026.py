"""
Step 5: 16 June 2025 next to the three 2026 dates of orbit-model (q1, without and with the qr2 rolls).
Colours as step4_plots.py: 16 June in the tab10 colour, the 2026 dates in greys. (|C-| per date, with the
2026 dates and the measured value of 19 Aug: output/matching/plots/c_minus_groups.png of step 4.)

output/matching/plots/
    orbits_vs_2026.png      measured closed orbit x and y along the ring (BPMs), the four dates
    f1001_vs_2026.png       |f1001| along the ring, one row per date (no roll solid, qr2 dotted)
output/matching/cminus_vs_2026.csv   |C-| (twiss and f1001), orbit rms of the model, per date and config

    python step5_compare_2026.py      (after steps 1-3)
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import common as C
from common import M

plt.rcParams.update({"font.family": "serif", "font.size": 15})
REF_COLORS = ["0.25", "0.5", "0.7"]
CONFIGS = {f"{C.SHIFT_CONFIG}__none": ("-", "no roll"), f"{C.SHIFT_CONFIG}__{C.QUAD_ROLL}": (":", C.QUAD_ROLL)}


def main():
    group = next(iter(C.GROUPS))
    keys = [group] + list(C.REF_2026)
    labels = {group: C.GROUPS[group]["label"]} | C.REF_2026
    cols = {group: plt.get_cmap("tab10")(0)} | dict(zip(C.REF_2026, REF_COLORS))
    out_dir = {group: C.OUTPUT / group} | {d: C.ORBIT_MODEL / "output" / d for d in C.REF_2026}
    C.PLOTS.mkdir(parents=True, exist_ok=True)
    line = M.load_line()

    # ------------------------------------------------------------ measured orbits
    targets = {group: C.load_target(line, group)} | {d: M.load_target(line, d) for d in C.REF_2026}
    fig, axes = plt.subplots(2, 1, figsize=(20, 10), sharex=True)
    for ax, p, c in zip(axes, "HV", "xy"):
        for k in keys:
            t = targets[k][p]
            rms = np.sqrt((t.mean_mm**2).mean())
            ax.plot(t.s_m, t.mean_mm, "-o", color=cols[k], ms=4, lw=1.2 if k == group else 0.9,
                    alpha=1 if k == group else 0.8, zorder=3 if k == group else 2,
                    label=f"{labels[k]} (rms {rms:.2f} mm, {len(t)} BPMs)")
        ax.set_ylabel(f"{c} [mm]")
        ax.grid(alpha=0.3)
        ax.legend(loc="upper right", fontsize=12, ncol=2, frameon=False)
    axes[0].set_title("Measured closed orbit (mean of the cycles before the RF sweep / at $\\delta$ = 0)")
    axes[-1].set_xlabel("s [m]")
    axes[-1].set_xlim(0, 6911.5)
    fig.tight_layout()
    fig.savefig(C.PLOTS / "orbits_vs_2026.png", dpi=120)
    plt.close(fig)

    # ------------------------------------------------------------ f1001
    fig, axes = plt.subplots(len(keys), 1, figsize=(18, 3.5 * len(keys)), sharex=True, sharey=True)
    rows = []
    for ax, k in zip(axes, keys):
        f = np.load(out_dir[k] / "f1001.npz")
        an = pd.read_csv(out_dir[k] / "analysis.csv").set_index("config")
        for cfg, (ls, lab) in CONFIGS.items():
            r = an.loc[cfg]
            ax.plot(f["s"], np.abs(f[cfg]) * 1e2, ls, color=cols[k], lw=1.4,
                    label=f"{lab}: $|C^-|$ = {r.cminus_xsuite * 1e3:.2f}e-3")
            rows.append(dict(date=k, label=labels[k], config=cfg, cminus_xsuite=r.cminus_xsuite,
                             cminus_f1001=r.cminus_f1001, f1001_mean=r.f1001_mean,
                             model_std_x_ring_mm=r.model_std_x_ring_mm, model_std_y_ring_mm=r.model_std_y_ring_mm,
                             res_rms_x_mm=r.res_rms_x_mm, res_rms_y_mm=r.res_rms_y_mm, delta=r.delta))
        ax.text(0.01, 0.95, labels[k], transform=ax.transAxes, va="top")
        ax.set_ylabel(r"$|f_{1001}|$ [$10^{-2}$]")
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.3)
        ax.legend(loc="upper right", fontsize=12, frameon=False, ncol=2)
    axes[-1].set_xlabel("s [m]")
    axes[-1].set_xlim(0, 6911.5)
    fig.tight_layout()
    fig.savefig(C.PLOTS / "f1001_vs_2026.png", dpi=120)
    plt.close(fig)

    df = pd.DataFrame(rows)
    df.to_csv(C.OUTPUT / "cminus_vs_2026.csv", index=False)
    print(df[["label", "config", "cminus_xsuite", "model_std_y_ring_mm", "res_rms_x_mm", "res_rms_y_mm"]]
          .round(5).to_string(index=False))


if __name__ == "__main__":
    main()
