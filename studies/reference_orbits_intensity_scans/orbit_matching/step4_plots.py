"""
Step 4: plots, with the layouts of orbit-model/step6_plots.py. One colour per reference group (the
order of common.GROUPS, as in ../orbit_retrieval); the 2026 dates of orbit-model (q1) in greys.

output/plots/
    c_minus_groups.png      left: |C-| per group (doglegs only, fitted quad shifts without / with the
                            medium quad rolls qr2), the 2026 dates of orbit-model next to it and the
                            measured |C-| of 19 Aug 2026; right: |C-| against the rms vertical model orbit
    shifts_comparison.png   fitted quad shifts along the ring, all groups
    f1001_comparison.png    |f1001| along the ring, one row per group (no roll and qr2)
output/<group>/plots/
    orbit_and_shifts.png    model orbit (every element) vs measured, and the added quad shifts
    orbit_residual.png      measured vs model at the BPMs, and the residual
    f1001.png               |f1001|, Re, Im along the ring (no roll and qr2)

    python step4_plots.py [--groups ...] [--no-2026]
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import common as C
from common import M

plt.rcParams.update({"font.family": "serif", "font.size": 15})
ROLL_LS = {"": "-", C.QUAD_ROLL: ":"}
REF_COLORS = ["0.25", "0.5", "0.7"]


def group_color(g):
    return plt.get_cmap("tab10")(list(C.GROUPS).index(g))


def handle(c, m, lab, mfc=None, ms=11):
    return plt.Line2D([], [], color=c, marker=m, ls="", ms=ms, mec="k", mew=0.5, mfc=mfc or c, label=lab)


def ref_2026():
    """analysis rows (q1, no roll and qr2) and |C-| with the doglegs only, of the orbit-model dates"""
    from dates import DATES
    out = {}
    for d in C.REF_2026:
        p = C.ORBIT_MODEL / "output" / d / "analysis.csv"
        if not p.exists():
            continue
        df = pd.read_csv(p).fillna({"quad_roll": "", "sext_roll": ""})
        df = df[(df.shift_config == C.SHIFT_CONFIG) & (df.sext_roll == "") & df.quad_roll.isin(["", C.QUAD_ROLL])]
        ln = M.load_line()
        M.Matcher(ln, M.load_target(ln, d), {k: DATES[d][k] for k in ("qx", "qy", "xix", "xiy")})
        out[d] = df.assign(cminus_doglegs=ln.twiss4d().c_minus)
    return out


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--groups", nargs="+")
    a.add_argument("--no-2026", action="store_true", help="leave out the 2026 dates of orbit-model")
    args = a.parse_args()
    groups = [g for g in (args.groups or C.available_groups()) if (C.OUTPUT / g / "analysis.csv").exists()]
    dfs = {g: pd.read_csv(C.OUTPUT / g / "analysis.csv").fillna({"quad_roll": "", "sext_roll": ""}) for g in groups}
    refs = {} if args.no_2026 else ref_2026()
    C.PLOTS.mkdir(parents=True, exist_ok=True)
    line = M.load_line()
    quads = M.main_quads(line)
    spos = M.element_positions(line, quads)
    sq = np.array([spos[n] for n in quads])
    oq = np.argsort(sq)

    # ------------------------------------------------------------ |C-| per group, and against the vertical orbit
    cols = {g: group_color(g) for g in groups} | {d: REF_COLORS[i] for i, d in enumerate(refs)}
    labels = {g: C.GROUPS[g]["label"] for g in groups} | dict(C.REF_2026)
    keys = groups + list(refs)
    rows = dfs | refs
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(22, 8.5), gridspec_kw=dict(width_ratios=(1.4, 1)))
    for i, k in enumerate(keys):
        df = rows[k]
        a1.plot(i - 0.25, df.cminus_doglegs.iloc[0] * 1e3, "s", color="k", ms=11, mec="k", mew=0.5)
        for _, r in df.iterrows():
            rolled = r.quad_roll != ""
            a1.plot(i + (0.15 if rolled else -0.05), r.cminus_xsuite * 1e3, "D" if rolled else "o", color=cols[k],
                    ms=10 if rolled else 12, mec="k", mew=0.5)
            a2.plot(r.model_std_y_ring_mm, r.cminus_xsuite * 1e3, "D" if rolled else "o", color=cols[k], ms=11,
                    mec="k", mew=0.6, mfc="white" if rolled else cols[k])
        if k == CMINUS[0]:
            a1.errorbar(i + 0.33, CMINUS[1] * 1e3, CMINUS[2] * 1e3, fmt="*", color="k", ms=18, capsize=4)
    if refs:
        a1.axvline(len(groups) - 0.5, color="k", lw=0.8, alpha=0.5)
    a1.set_xticks(range(len(keys)), [labels[k] for k in keys], rotation=25, ha="right")
    a1.set_xlim(-0.55, len(keys) - 0.45)
    a1.set_ylabel(r"$|C^-|$ [$10^{-3}$]")
    a1.legend(handles=[handle("k", "s", "Doglegs only"), handle("0.6", "o", "Fitted quad shifts, no roll"),
                       handle("0.6", "D", f"With quad rolls ({C.QUAD_ROLL}, 19 Aug 2026 fit)"),
                       handle("k", "*", "Measured (19 Aug 2026)")], loc="upper left", frameon=False, fontsize=13)
    a2.set_xlabel("rms vertical model orbit [mm]")
    a2.legend(handles=[handle(cols[k], "o", labels[k]) for k in keys]
              + [handle("0.6", "o", "Filled: no roll"), handle("0.6", "D", f"Open: {C.QUAD_ROLL}", mfc="white")],
              loc="upper left", frameon=False, fontsize=12, ncol=2)
    for ax in (a1, a2):
        ax.grid(alpha=0.3)
        ax.set_ylim(0, 11.5)
    fig.tight_layout()
    fig.savefig(C.PLOTS / "c_minus_groups.png", dpi=130)
    plt.close(fig)

    # ------------------------------------------------------------ fitted quad shifts, all groups
    scs = {g: M.read_json(C.OUTPUT / g / "shift_configs.json")[C.SHIFT_CONFIG] for g in groups}
    fig, axes = plt.subplots(2, 1, figsize=(20, 10), sharex=True)
    for j, (ax, c) in enumerate(zip(axes, "xy")):
        for g in groups:
            add = scs[g]["added_shifts_um"]
            ax.plot(sq[oq], [add[quads[k]][j] for k in oq], "-s", color=cols[g], ms=5, lw=0.6, alpha=0.8,
                    label=f"{labels[g]} ({g[:8]})")
        ax.set_ylabel(f"Quad shift {c} [$\\mu$m]")
        ax.grid(alpha=0.3)
    axes[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncol=4, frameon=False,
                   title=f"Fitted quad shifts ({C.SHIFT_CONFIG}: random {C.RMS_QUAD_UM:.0f} $\\mu$m rms seed {C.QUAD_SEED}, then fitted)")
    axes[-1].set_xlabel("s [m]")
    axes[-1].set_xlim(0, 6911.5)
    fig.tight_layout()
    fig.savefig(C.PLOTS / "shifts_comparison.png", dpi=120)
    plt.close(fig)

    # ------------------------------------------------------------ f1001, all groups
    fig, axes = plt.subplots(len(groups), 1, figsize=(18, 3.5 * len(groups)), sharex=True, squeeze=False)
    for ax, g in zip(axes[:, 0], groups):
        f = np.load(C.OUTPUT / g / "f1001.npz")
        for _, r in dfs[g].iterrows():
            ax.plot(f["s"], np.abs(f[r.config]) * 1e2, ROLL_LS[r.quad_roll], color=cols[g], lw=1.4,
                    label=r.quad_roll or "no roll")
        ax.text(0.01, 0.95, f"{labels[g]} ({g[:8]})", transform=ax.transAxes, va="top")
        ax.set_ylabel(r"$|f_{1001}|$ [$10^{-2}$]")
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.3)
    axes[0, 0].legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncol=2, frameon=False, fontsize=12)
    axes[-1, 0].set_xlabel("s [m]")
    axes[-1, 0].set_xlim(0, 6911.5)
    fig.tight_layout()
    fig.savefig(C.PLOTS / "f1001_comparison.png", dpi=120)
    plt.close(fig)

    for g in groups:
        dp = C.OUTPUT / g / "plots"
        dp.mkdir(exist_ok=True)
        sc, target, col = scs[g], C.load_target(line, g), cols[g]

        # -------------------------------------------------------- orbit + shifts
        M.apply_config(line, sc)
        tw = line.twiss4d(delta0=sc["delta"], only_orbit=True)
        fig, axes = plt.subplots(4, 1, figsize=(20, 20), sharex=True)
        for j, (p, c) in enumerate((("H", "x"), ("V", "y"))):
            ax, axs = axes[2 * j], axes[2 * j + 1]
            ax.plot(tw.s, tw[c] * 1e3, color=col, lw=2, label="Model (every element)" if j == 0 else None)
            ax.plot(target[p].s_m, target[p].mean_mm, "x", color="k", ms=8, mew=1.6, zorder=5,
                    label="Measured (BPM)" if j == 0 else None)
            v = np.array([sc["added_shifts_um"][quads[i]][j] for i in oq])
            axs.plot(sq[oq], v, "-", color=col, alpha=0.25, lw=1)
            axs.plot(sq[oq], v, "s", color=col, ms=8, mew=0)
            ax.set_ylabel(f"{c} [mm]")
            axs.set_ylabel(f"Added quad shift {c} [$\\mu$m]")
        for ax in axes:
            ax.grid(alpha=0.3)
        axes[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncol=2, frameon=False,
                       title=f"{labels[g]} ({g}), {C.SHIFT_CONFIG}, " + r"$\delta$" + f" = {sc['delta']:.1e}")
        axes[-1].set_xlabel("s [m]")
        axes[-1].set_xlim(0, 6911.5)
        fig.tight_layout()
        fig.savefig(dp / "orbit_and_shifts.png", dpi=120)
        plt.close(fig)

        # -------------------------------------------------------- residual at the BPMs
        fit = pd.read_csv(C.OUTPUT / g / "orbit_fit.csv")
        r = pd.read_csv(C.OUTPUT / g / "orbit_summary.csv").iloc[0]
        fig, axes = plt.subplots(4, 1, figsize=(18, 14), sharex=True, height_ratios=[3, 1, 3, 1])
        for i, (p, c) in enumerate((("H", "x"), ("V", "y"))):
            ax, axr = axes[2 * i], axes[2 * i + 1]
            f = fit[fit.plane == p]
            ax.plot(f.s_m, f.model_mm, "o", color=col, ms=4,
                    label=f"{C.SHIFT_CONFIG}: residual rms {r.res_rms_x_mm:.2f} (x) / {r.res_rms_y_mm:.2f} (y) mm, " + r"$\delta$" + f" = {r.delta:.1e}")
            axr.plot(f.s_m, f.residual_mm, ".", color=col)
            ax.plot(f.s_m, f.mean_mm, "x", color="k", ms=8, mew=1.5, label="Measured", zorder=5)
            ax.set_ylabel(f"{c} at the BPMs [mm]")
            axr.axhline(0, color="k", lw=0.6)
            axr.set_ylabel(f"Meas. $-$ model\n{c} [mm]", fontsize=12)
            for x in (ax, axr):
                x.grid(alpha=0.3)
        axes[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=12)
        axes[-1].set_xlabel("s [m]")
        axes[-1].set_xlim(0, 6911.5)
        fig.tight_layout()
        fig.savefig(dp / "orbit_residual.png", dpi=120)
        plt.close(fig)

        # -------------------------------------------------------- f1001
        f = np.load(C.OUTPUT / g / "f1001.npz")
        fig, axes = plt.subplots(3, 1, figsize=(18, 15), sharex=True)
        for _, r in dfs[g].iterrows():
            z = f[r.config]
            for ax, v in zip(axes, (np.abs(z), z.real, z.imag)):
                ax.plot(f["s"], v * 1e2, ROLL_LS[r.quad_roll], color=col, lw=1.3,
                        label=f"{r.quad_roll or 'no roll'}: " + r"$|C^-|$" + f" = {r.cminus_xsuite * 1e3:.1f}e-3" if ax is axes[0] else None)
        for ax, lab in zip(axes, (r"$|f_{1001}|$", r"Re $f_{1001}$", r"Im $f_{1001}$")):
            ax.set_ylabel(lab + r" [$10^{-2}$]")
            ax.grid(alpha=0.3)
        axes[0].set_ylim(bottom=0)
        axes[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncol=2, frameon=False, fontsize=12)
        axes[-1].set_xlabel("s [m]")
        axes[-1].set_xlim(0, f["s"][-1])
        fig.tight_layout()
        fig.savefig(dp / "f1001.png", dpi=120)
        plt.close(fig)
        print(g, "plots done", flush=True)


CMINUS = C.CMINUS_MEASURED

if __name__ == "__main__":
    main()
