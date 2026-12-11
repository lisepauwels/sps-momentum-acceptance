"""
Load the matched closed orbits of orbits/<name>.json (quad shifts only, built by make_orbit_files.py)
and the quad rolls of quad_rolls.json onto an SPS line.

    import orbits as O
    line = O.load_line()
    orbit = O.load_orbit("20260819")
    O.apply_orbit(line, orbit)                        # quad shifts + tune/chroma knobs of that orbit
    O.apply_orbit(line, orbit, rolls=O.load_quad_rolls("qr2"))   # + quad rolls
    tw = O.twiss_orbit(line, orbit)                   # twiss4d at the fitted delta

Shifts are totals (doglegs included): they are set, not added, so orbits can be applied one after the
other on the same line. Rolls are reset on every call (apply_orbit without rolls = no rolls).

Run as a script (xcoll env) for the overview plots in plots/:
    python orbits.py [--delta0] [--rolls qr2] [--orbits 20260819 20251010_svd_corr ...]
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ORBITS = HERE / "orbits"
QUAD_ROLLS = HERE / "quad_rolls.json"
PLOTS = HERE / "plots"
# line of the orbit matching (copy of sps-xsuite-model/orbit-model/sps_inj_q20.json): the aperture line
# data/sps_with_aperture_inj_q20_beam_sagitta4.json with the sagitta correction of the dipoles
# (rbend_shift = 1.1e-3 on mba/mbb, orbit-model/preparing_line.ipynb); apertures and doglegs included
LINE = HERE / "sps_with_aperture_inj_q20.json"


# ---------------------------------------------------------------- loading
def list_orbits():
    """Names of the saved orbits, 2025 first, then 2026."""
    return sorted(p.stem for p in ORBITS.glob("*.json"))


def load_orbit(name):
    """orbits/<name>.json as a dict (see make_orbit_files.py for the keys)."""
    return json.loads((ORBITS / f"{name}.json").read_text())


def load_quad_rolls(roll="qr2", shift_config="q1"):
    """{quad: rot_s_rad} of one roll set. Sets qr1/qr2/qr3 (97/148/272 urad rms for q1) were fitted on
    19 Aug 2026 to |C-| = 8.0e-3, per shift configuration; all saved orbits are q1."""
    return json.loads(QUAD_ROLLS.read_text())[shift_config][roll]["rolls"]


def quad_roll_info(shift_config="q1"):
    """Metadata of the roll sets (seed, target, rms, max, angle) without the rolls."""
    sets = json.loads(QUAD_ROLLS.read_text())[shift_config]
    return {k: {kk: vv for kk, vv in v.items() if kk != "rolls"} for k, v in sets.items()}


def load_line(path=LINE):
    import xtrack as xt
    return xt.load(str(path))


# ---------------------------------------------------------------- applying
def apply_orbit(line, orbit, rolls=None, knobs=True):
    """Set the quad shifts (totals) of an orbit, its quad rolls (reset first) and its knobs.

    orbit: name or dict from load_orbit; rolls: {quad: rad} or None (no rolls);
    knobs: True to set kqf0/kqd0/qph/qpv as matched with that orbit (tunes and chroma of that day)."""
    if isinstance(orbit, str):
        orbit = load_orbit(orbit)
    ed = line.element_dict
    for n in orbit["shifts"]:
        ed[n].rot_s_rad = 0.0
    for n, (x, y) in orbit["shifts"].items():
        ed[n].shift_x, ed[n].shift_y = x, y
    for n, r in (rolls or {}).items():
        ed[n].rot_s_rad = r
    if knobs:
        for k, v in orbit["knobs"].items():
            line.vars[k] = v
    return orbit


def twiss_orbit(line, orbit, delta0=None):
    """twiss4d at the fitted momentum offset of the orbit (delta0=None) or at a given delta0."""
    if isinstance(orbit, str):
        orbit = load_orbit(orbit)
    return line.twiss4d(delta0=orbit["delta"] if delta0 is None else delta0)


# ---------------------------------------------------------------- plots
def _style(ax, ylabel):
    ax.set_ylabel(ylabel, fontsize=16)
    ax.tick_params(labelsize=14)
    ax.grid(alpha=0.3)


def plot_all(results, fname):
    """x(s), y(s) of every orbit on top of each other."""
    fig, axs = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    colors = plt.cm.tab10(np.arange(len(results)))
    for c, (orbit, tw) in zip(colors, results):
        axs[0].plot(tw.s, tw.x * 1e3, color=c, lw=0.8, label=orbit["label"])
        axs[1].plot(tw.s, tw.y * 1e3, color=c, lw=0.8)
    _style(axs[0], "x [mm]")
    _style(axs[1], "y [mm]")
    axs[1].set_xlabel("s [m]", fontsize=16)
    axs[0].legend(fontsize=11, ncol=4, loc="upper right")
    fig.tight_layout()
    fig.savefig(fname)
    return fig


def plot_each(results, fname):
    """One row per orbit: model x(s), y(s) and the measured BPM orbit used in the fit."""
    n = len(results)
    fig, axs = plt.subplots(n, 2, figsize=(16, 2.6 * n), sharex=True, squeeze=False)
    for i, (orbit, tw) in enumerate(results):
        s = orbit["summary"]
        for j, (plane, coord, res) in enumerate((("H", "x", "res_rms_x_mm"), ("V", "y", "res_rms_y_mm"))):
            ax = axs[i, j]
            m = orbit["measured"][plane]
            ax.plot(tw.s, tw[coord] * 1e3, color="C0", lw=0.7, label="model")
            ax.plot(m["s_m"], m["mean_mm"], ".", color="C3", ms=4, label="measured (BPM)")
            ax.set_title(f"{orbit['label']}  —  δ = {orbit['delta']:.1e}, residual rms {s[res]:.2f} mm",
                         fontsize=12)
            _style(ax, f"{coord} [mm]")
    for ax in axs[-1]:
        ax.set_xlabel("s [m]", fontsize=16)
    axs[0, 0].legend(fontsize=11, loc="upper right")
    fig.tight_layout()
    fig.savefig(fname)
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--orbits", nargs="*", default=None, help="default: all saved orbits")
    ap.add_argument("--rolls", default=None, help="quad-roll set on top (qr1/qr2/qr3), default none")
    ap.add_argument("--delta0", action="store_true", help="twiss at delta=0 instead of the fitted delta")
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    names = args.orbits or list_orbits()
    rolls = load_quad_rolls(args.rolls) if args.rolls else None
    line = load_line()

    results = []
    print(f"{'orbit':22s} {'qx':>8s} {'qy':>8s} {'dqx':>7s} {'dqy':>7s} {'x rms':>6s} {'y rms':>6s} {'c_minus':>8s}")
    for name in names:
        orbit = apply_orbit(line, name, rolls=rolls)
        tw = twiss_orbit(line, orbit, delta0=0.0 if args.delta0 else None)
        results.append((orbit, tw))
        print(f"{name:22s} {tw.qx:8.4f} {tw.qy:8.4f} {tw.dqx:7.2f} {tw.dqy:7.2f} "
              f"{np.std(tw.x) * 1e3:6.2f} {np.std(tw.y) * 1e3:6.2f} {tw.c_minus:8.2e}")

    PLOTS.mkdir(exist_ok=True)
    tag = (f"_{args.rolls}" if args.rolls else "") + ("_delta0" if args.delta0 else "")
    plot_all(results, PLOTS / f"orbits_xy{tag}.png")
    plot_each(results, PLOTS / f"orbits_vs_measured{tag}.png")
    print(f"plots in {PLOTS}")


if __name__ == "__main__":
    main()
