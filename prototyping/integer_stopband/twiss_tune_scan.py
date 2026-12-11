"""
Static twiss scan towards the integer, for every saved orbit: the twiss at a list of Qx knob values
(qh_setvalue) closer and closer to 20, saved for later use, plus beta-beating plots.

Per run, the same line as run_stopband_sweep.py up to the match (no TIDP, no tracking):
    line -> RF (one 200 MHz cavity, 3 MV) -> May 2026 errors -> orbit + quad rolls (qr2)
    -> match Q = 20.13/20.18, xi = 0.505/0.300 -> for each knob value: qh_setvalue = qx, twiss 6d.
No re-matching during the scan: Q_y (qv_setvalue) and the chroma knobs stay at their matched values.
The scan stops at the first knob value where the closed orbit or the twiss fails (near Qx = 20).

Runs:
    ideal      design line: no errors, no orbit, no rolls, matched the same way (the reference)
    none       no orbit: errors + quad rolls only (same as death_turns_no_orbit.json)
    <orbit>    every orbits/<name>.json

Beta beating (all plots):
    dbeta/beta = (beta_run(Q) - beta_design(20.13)) / beta_design(20.13)
    run = the machine with its orbit at knob value Q; reference = design line at the nominal tune.
Runs are ordered and coloured by the rms orbit in x at the BPMs at Q = 20.13 (summary.json).

Outputs (outputs_twiss_scan/):
    twiss_<tag>.npz      all twisses of one run (np.load). Keys:
                           name, s, element_type   (n_rows,)   rows kept: all but apertures and drifts
                           qx_knob                 (n_q,)      knob values that converged
                           <col>                   (n_q, n_rows) for col in COLUMNS (betx, bety, x, ...)
                         .npz files are git-ignored (~3.5 MB each).
    summary.json         per run and knob value: tunes (6d, 4d), chroma, |C-|, orbit rms, rms/max beating
    plots/per_orbit/<tag>.png        one run: beating in x and y vs s, one curve per Q (plasma)
    plots/per_orbit/all_{x,y}.png    one panel per run, sorted by orbit rms x, one curve per Q (plasma)
    plots/per_tune/qx_<Q>.png        one Q: beating in x and y vs s, one curve per run (viridis = rms x)
    plots/per_tune/all_{x,y}.png     one panel per Q, one curve per run (viridis = rms x)
    plots/overview_beta_beating.png  rms and max over s of the beating vs Q - 20, all runs (viridis = rms x)

    python twiss_tune_scan.py                          # all runs not done yet, then the plots
    python twiss_tune_scan.py --orbits 20260819 none   # some runs
    python twiss_tune_scan.py --qx 20.05 20.01 20.005  # other knob values
    python twiss_tune_scan.py --plots-only

Use the scans:
    import twiss_tune_scan as T
    sc = T.load_scan("20260819")                   # dict of arrays (see above)
    bb = T.beta_beating(sc)                        # {'x': (n_q, n_rows), 'y': ..., 'qx_knob', 's', 'name'}
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import xtrack as xt  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import orbits as O  # noqa: E402
import run_stopband_sweep as R  # noqa: E402

OUT = HERE / "outputs_twiss_scan"
PLOTS = OUT / "plots"
SUMMARY = OUT / "summary.json"

IDEAL = "ideal"
# knob values (qh_setvalue), closer and closer to the integer (the first one is the matched working point)
QX_KNOBS = [20.13, 20.10, 20.08, 20.06, 20.05, 20.04, 20.035, 20.03, 20.025, 20.02, 20.0175, 20.015,
            20.0125, 20.01, 20.009, 20.008, 20.007, 20.006, 20.005, 20.004, 20.003, 20.0025, 20.002,
            20.0015, 20.001, 20.0005]
COLUMNS = ["betx", "bety", "alfx", "alfy", "mux", "muy", "x", "y", "px", "py", "dx", "dy"]


# ---------------------------------------------------------------- line set-up
def prepare_line(name):
    """Line matched at 20.13/20.18 (run_stopband_sweep.prepare_line), or the bare one for 'ideal'."""
    if name != IDEAL:
        return R.prepare_line(name)[0]
    line = xt.load(R.LINE_PATH)
    for cav in line.get_table().rows.match(element_type="Cavity").name:
        line[cav].frequency = 200e6
        line[cav].lag = 180
        line[cav].voltage = 0
    line["actcse.31632"].voltage = 3.0e6
    R.match_tune_chroma(line)
    return line


def tag_of(name):
    return R.file_tag(name)             # none -> no_orbit


def scan_path(name):
    return OUT / f"twiss_{tag_of(name)}.npz"


def run(name, qx_knobs):
    t0 = time.time()
    line = prepare_line(name)
    tt = line.get_table()
    keep = ~np.isin(tt.element_type, ["Drift", "DriftSlice"]) & ~np.char.endswith(tt.name.astype(str), "_aper")
    keep_names = set(tt.name[keep])
    data = {c: [] for c in COLUMNS}
    rows, scalars, done = None, [], []
    for qx in qx_knobs:
        line.env["qh_setvalue"] = qx    # no re-matching: same settings in every run
        try:
            tw = line.twiss(method="6d")
            tw4 = line.twiss4d()
        except Exception as e:      # closed orbit / twiss lost near the integer
            print(f"[{name}] qh_setvalue = {qx}: twiss failed ({type(e).__name__}), scan stopped")
            break
        if rows is None:
            rows = np.array([n in keep_names for n in tw.name])
            base = dict(name=np.array(tw.name)[rows].astype(str), s=np.array(tw.s)[rows])
            et = dict(zip(tt.name, tt.element_type))
            base["element_type"] = np.array([et.get(n, "") for n in base["name"]]).astype(str)
        for c in COLUMNS:
            data[c].append(np.array(tw[c])[rows])
        rms_x, rms_y = R.bpm_rms(tw)
        scalars.append(dict(qx_knob=qx, qx=float(tw.qx), qy=float(tw.qy), qx_4d=float(tw4.qx),
                           
                            qy_4d=float(tw4.qy), dqx=float(tw.dqx), dqy=float(tw.dqy),
                            c_minus=float(tw.c_minus), orbit_rms_x_mm=rms_x, orbit_rms_y_mm=rms_y))
        done.append(qx)
        print(f"[{name}] knob {qx:.4f}: qx = {tw.qx:.5f} (4d {tw4.qx:.5f}) qy = {tw.qy:.5f} "
              f"|C-| = {tw.c_minus:.2e}")
    if not done:
        raise RuntimeError(f"{name}: no twiss converged")
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(scan_path(name), qx_knob=np.array(done), **base,
                        **{c: np.array(v) for c, v in data.items()})
    print(f"[{name}] {len(done)} twisses saved in {scan_path(name).name} ({time.time() - t0:.0f} s)")
    return scalars


# ---------------------------------------------------------------- analysis
REF_RUN = IDEAL                         # reference: design line at its first knob value (20.13)
REF_FILE = None                         # path of the reference scan, None: scan_path(REF_RUN)
LABELS = {"none": "no orbit (rolls only)", IDEAL: "design (no errors)"}
QLABEL = "Q_x (qh_setvalue)"
FORMULA = r"$(\beta^{run}_%s(Q) - \beta^{design}_%s(20.13))\ /\ \beta^{design}_%s(20.13)$"


def formula(p):
    return FORMULA % (p, p, p)


def load_scan(name):
    """All twisses of one run: dict of arrays (keys in the module docstring)."""
    with np.load(scan_path(name)) as f:
        return {k: f[k] for k in f.files}


def reference_scan():
    with np.load(REF_FILE or scan_path(REF_RUN)) as f:
        return {k: f[k] for k in f.files}


def beta_beating(scan, ref=None):
    """(bet_run(Q) - bet_ref(20.13)) / bet_ref(20.13) in x and y, for each knob value Q of `scan`.
    ref: scan of the reference (default: the design line), taken at its first knob value (20.13).
    Rows: the elements in both, in the order of `scan`."""
    ref = reference_scan() if ref is None else ref
    pos = {n: i for i, n in enumerate(ref["name"])}
    s_rows = np.array([i for i, n in enumerate(scan["name"]) if n in pos])
    r_rows = np.array([pos[n] for n in scan["name"][s_rows]])
    out = dict(qx_knob=scan["qx_knob"], s=scan["s"][s_rows], name=scan["name"][s_rows])
    for p in "xy":
        b0 = ref[f"bet{p}"][0, r_rows]
        out[p] = (scan[f"bet{p}"][:, s_rows] - b0) / b0
    return out


def run_names():
    return [n for n in [IDEAL, "none"] + O.list_orbits() if scan_path(n).exists()]


def run_label(name):
    return LABELS.get(name) or O.load_orbit(name)["label"]


def orbit_rms_x():
    """rms orbit in x at the BPMs at Q = 20.13 per run (mm), from summary.json."""
    summary = json.loads(SUMMARY.read_text())
    return {n: summary[tag_of(n)][0]["orbit_rms_x_mm"] for n in run_names()}


def sorted_runs():
    """Runs sorted by orbit rms x (the design line first)."""
    rms = orbit_rms_x()
    return sorted(run_names(), key=lambda n: (n != IDEAL, rms[n])), rms


# ---------------------------------------------------------------- colours
def knob_colors(qs):
    """One plasma colour per knob value (dark = 20.13, yellow = closest to 20) and a discrete colourbar
    with every value labelled; the same knob value has the same colour in every plot."""
    qs = np.sort(np.unique(np.round(qs, 6)))[::-1]
    cmap = matplotlib.colors.ListedColormap(plt.cm.plasma(np.linspace(0, 0.92, len(qs))))
    norm = matplotlib.colors.BoundaryNorm(np.arange(len(qs) + 1) - 0.5, len(qs))
    color = {float(q): cmap(i) for i, q in enumerate(qs)}

    def colorbar(fig, axs):
        cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axs, pad=0.01,
                          ticks=np.arange(len(qs)))
        cb.set_ticklabels([f"{q:.4f}" for q in qs])
        cb.ax.tick_params(labelsize=10)
        cb.ax.invert_yaxis()
        cb.set_label(QLABEL, fontsize=14)
        return cb
    return color, colorbar


def rms_colors(rms):
    """viridis colour per run by its orbit rms x (design line: black)."""
    vals = [v for n, v in rms.items() if n != IDEAL]
    norm = plt.Normalize(min(vals), max(vals))
    cmap = plt.cm.viridis
    color = {n: ("k" if n == IDEAL else cmap(norm(v) * 0.95)) for n, v in rms.items()}

    def colorbar(fig, axs):
        cb = fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(norm.vmin, norm.vmin + (norm.vmax - norm.vmin)
                                                                   / 0.95), cmap=cmap), ax=axs, pad=0.01)
        cb.set_label("orbit rms x at the BPMs [mm]", fontsize=14)
        return cb
    return color, colorbar


def q_of(qs, q):
    return float(round(q, 6))


# ---------------------------------------------------------------- plots: per orbit
def plot_one_orbit(name, bb, color, colorbar, rms, fname):
    fig, axs = plt.subplots(2, 1, figsize=(15, 8), sharex=True)
    for k, q in enumerate(bb["qx_knob"]):
        for ax, p in zip(axs, "xy"):
            ax.plot(bb["s"], bb[p][k] * 100, color=color[q_of(None, q)], lw=0.7)
    for ax, p in zip(axs, "xy"):
        ax.set_ylabel(r"$\Delta\beta_%s/\beta_%s$ [%%]" % (p, p), fontsize=16)
        ax.set_title(r"$\Delta\beta_%s/\beta_%s$ = " % (p, p) + formula(p), fontsize=14)
        ax.tick_params(labelsize=14)
        ax.grid(alpha=0.3)
    axs[1].set_xlabel("s [m]", fontsize=16)
    fig.suptitle(f"run = {run_label(name)} (orbit rms x = {rms[name]:.2f} mm);  Q = knob value of the curve",
                 fontsize=14)
    colorbar(fig, axs)
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_grid(panels, plane, fname, title, colorbar, ncol=3):
    """panels: list of (panel title, [(s, values, colour), ...])"""
    nrow = int(np.ceil(len(panels) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(7 * ncol, 3.2 * nrow), sharex=True, squeeze=False)
    for ax, (ptitle, curves) in zip(axs.flat, panels):
        for s, v, c in curves:
            ax.plot(s, v * 100, color=c, lw=0.6)
        ax.set_title(ptitle, fontsize=13)
        ax.tick_params(labelsize=11)
        ax.grid(alpha=0.3)
    for ax in axs.flat[len(panels):]:
        ax.set_visible(False)
    for ax in axs[:, 0]:
        ax.set_ylabel(r"$\Delta\beta_%s/\beta_%s$ [%%]" % (plane, plane), fontsize=13)
    for ax in axs[-1]:
        ax.set_xlabel("s [m]", fontsize=13)
    fig.suptitle(r"$\Delta\beta_%s/\beta_%s$ = " % (plane, plane) + formula(plane) + "\n" + title,
                 fontsize=15, y=1.02)
    fig.tight_layout()
    colorbar(fig, axs)
    fig.savefig(fname, dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_per_orbit(beatings, names, rms):
    out = PLOTS / "per_orbit"
    out.mkdir(parents=True, exist_ok=True)
    qs = np.concatenate([beatings[n]["qx_knob"] for n in names])
    color, colorbar = knob_colors(qs)
    for n in names:
        plot_one_orbit(n, beatings[n], color, colorbar, rms, out / f"{tag_of(n)}.png")
    for p in "xy":
        panels = [(f"{run_label(n)} — rms x {rms[n]:.2f} mm",
                   [(beatings[n]["s"], beatings[n][p][k], color[q_of(None, q)])
                    for k, q in enumerate(beatings[n]["qx_knob"])]) for n in names]
        plot_grid(panels, p, out / f"all_{p}.png",
                  "one panel per run (sorted by orbit rms x), colour = knob value Q", colorbar)


# ---------------------------------------------------------------- plots: per tune
def plot_per_tune(beatings, names, rms):
    out = PLOTS / "per_tune"
    out.mkdir(parents=True, exist_ok=True)
    color, colorbar = rms_colors(rms)
    qs = np.sort(np.unique(np.round(np.concatenate([beatings[n]["qx_knob"] for n in names]), 6)))[::-1]
    panels = {p: [] for p in "xy"}
    for q in qs:
        curves = {p: [] for p in "xy"}
        for n in names:
            k = np.flatnonzero(np.isclose(beatings[n]["qx_knob"], q, atol=1e-9))
            if len(k):
                for p in "xy":
                    curves[p].append((beatings[n]["s"], beatings[n][p][k[0]], color[n]))
        n_runs = len(curves["x"])
        fig, axs = plt.subplots(2, 1, figsize=(15, 8), sharex=True)
        for ax, p in zip(axs, "xy"):
            for s, v, c in curves[p]:
                ax.plot(s, v * 100, color=c, lw=0.7, ls="--" if c == "k" else "-")
            ax.set_ylabel(r"$\Delta\beta_%s/\beta_%s$ [%%]" % (p, p), fontsize=16)
            ax.set_title(r"$\Delta\beta_%s/\beta_%s$ = " % (p, p) + formula(p), fontsize=14)
            ax.tick_params(labelsize=14)
            ax.grid(alpha=0.3)
        axs[1].set_xlabel("s [m]", fontsize=16)
        fig.suptitle(f"Q = {q:.4f} (knob);  one curve per run ({n_runs} converged), colour = orbit rms x, "
                     "design line dashed black", fontsize=14)
        colorbar(fig, axs)
        fig.savefig(out / f"qx_{q:.4f}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        for p in "xy":
            panels[p].append((f"Q = {q:.4f}  ({n_runs} runs)", curves[p]))
    for p in "xy":
        plot_grid(panels[p], p, out / f"all_{p}.png",
                  "one panel per knob value Q, colour = orbit rms x (design line black)", colorbar, ncol=4)


# ---------------------------------------------------------------- plots: overview
def plot_overview(beatings, names, rms, fname):
    color, colorbar = rms_colors(rms)
    fig, axs = plt.subplots(2, 2, figsize=(15, 9), sharex=True)
    for n in names:
        bb = beatings[n]
        dq = bb["qx_knob"] - 20
        style = dict(color=color[n], marker="o", ms=3, lw=1.2, ls="--" if n == IDEAL else "-",
                     label=f"{run_label(n)} ({rms[n]:.2f} mm)")
        for j, p in enumerate("xy"):
            axs[0, j].plot(dq, np.sqrt(np.mean(bb[p] ** 2, axis=1)) * 100, **style)
            axs[1, j].plot(dq, np.max(np.abs(bb[p]), axis=1) * 100, **style)
    for j, p in enumerate("xy"):
        axs[0, j].set_ylabel(r"rms over s of $\Delta\beta_%s/\beta_%s$ [%%]" % (p, p), fontsize=13)
        axs[1, j].set_ylabel(r"max over s of |$\Delta\beta_%s/\beta_%s$| [%%]" % (p, p), fontsize=13)
        axs[1, j].set_xlabel(QLABEL + " − 20", fontsize=14)
    for ax in axs.flat:
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.invert_xaxis()
        ax.tick_params(labelsize=12)
        ax.grid(alpha=0.3, which="both")
    cb = colorbar(fig, axs)
    axs[0, 1].legend(fontsize=10, loc="upper left", bbox_to_anchor=(1.25, 1), title="run (orbit rms x)")
    fig.suptitle(r"$\Delta\beta/\beta$ = " + formula("x") + "  (same in y)", fontsize=14)
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)


def make_plots():
    if PLOTS.exists():
        for f in PLOTS.rglob("*.png"):
            f.unlink()
    PLOTS.mkdir(parents=True, exist_ok=True)
    names, rms = sorted_runs()
    ref = reference_scan()
    beatings = {n: beta_beating(load_scan(n), ref) for n in names}
    plot_per_orbit(beatings, names, rms)
    plot_per_tune(beatings, names, rms)
    plot_overview(beatings, names, rms, PLOTS / "overview_beta_beating.png")
    print(f"plots in {PLOTS}")


def add_beating_to_summary():
    """rms / max beating per knob value (w.r.t. the design line at 20.13) added to summary.json."""
    summary = json.loads(SUMMARY.read_text())
    ref = reference_scan()
    for name in run_names():
        bb = beta_beating(load_scan(name), ref)
        entries = {e["qx_knob"]: e for e in summary.get(tag_of(name), [])}
        for k, q in enumerate(bb["qx_knob"]):
            e = entries.get(float(q))
            if e is None:
                continue
            for key in [kk for kk in e if kk.startswith("bb")]:
                del e[key]
            for p in "xy":
                e[f"bb{p}_rms"] = float(np.sqrt(np.mean(bb[p][k] ** 2)))
                e[f"bb{p}_max"] = float(np.max(np.abs(bb[p][k])))
    SUMMARY.write_text(json.dumps(summary, indent=1))


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--orbits", nargs="*", default=None,
                    help="runs (orbit names, 'none', 'ideal'); default: ideal, none and all orbits")
    ap.add_argument("--qx", nargs="*", type=float, default=QX_KNOBS, help="qh_setvalue values, in order")
    ap.add_argument("--force", action="store_true", help="redo runs already saved")
    ap.add_argument("--plots-only", action="store_true")
    args = ap.parse_args()

    if not args.plots_only:
        names = args.orbits or [IDEAL, "none"] + O.list_orbits()
        summary = json.loads(SUMMARY.read_text()) if SUMMARY.exists() else {}
        for name in names:
            if scan_path(name).exists() and not args.force:
                print(f"[{name}] done, skipped (--force to redo)")
                continue
            summary[tag_of(name)] = run(name, args.qx)
            OUT.mkdir(exist_ok=True)
            SUMMARY.write_text(json.dumps(summary, indent=1))
    add_beating_to_summary()
    make_plots()


if __name__ == "__main__":
    main()
