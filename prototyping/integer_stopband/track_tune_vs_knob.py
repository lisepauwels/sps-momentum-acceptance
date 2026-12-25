"""
The 3000-turn tracking of run_stopband_sweep.py for one orbit, but turn by turn, with a twiss at every
turn: the tune knob (qh_setvalue) against the actual tunes of the line (6d twiss) during the sweep.

Same set-up as run_stopband_sweep.run (RF, May 2026 errors, orbit + quad rolls qr2, match, TIDP, matched
bunch, time-dependent knob qh_setvalue = 20.13 + dqx_per_turn * turn, scattering). At every turn n:
    knob set for turn n -> twiss 6d (time-dependent vars and scattering off) -> track 1 turn.
When the twiss fails (closed orbit lost near the integer) the tunes are NaN and the tracking goes on.

Outputs:
    outputs/turn_by_turn_<tag>.json    per turn: knob, qx, qy, dqx, dqy, c_minus, alive; + at_turn, state,
                                       delta of every particle (as in death_turns_<tag>.json)
    outputs/plots/<tag>_knob_vs_tune.png

    python track_tune_vs_knob.py                    # 19 Aug 2026
    python track_tune_vs_knob.py --orbit none       # no orbit (any name of orbits/, 'none')
    python track_tune_vs_knob.py --plots-only --orbit 20260819
"""
import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import xobjects as xo  # noqa: E402
import xpart as xp  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_stopband_sweep as R  # noqa: E402


def out_path(name):
    return R.OUT / f"turn_by_turn_{R.file_tag(name)}.json"


def run(name, args):
    t_start = time.time()
    line, orbit = R.prepare_line(name)
    env = line.env
    R.install_tidp(line)
    tw0 = line.twiss(method="6d")
    rms_x, rms_y = R.bpm_rms(tw0)
    part = xp.generate_matched_gaussian_bunch(nemitt_x=R.NEMITT_X, nemitt_y=R.NEMITT_Y, sigma_z=R.SIGMA_Z,
                                              num_particles=args.num_particles, line=line)
    n0 = len(part.x)
    dqx_per_turn = args.dqx / args.num_turns
    t_rev = line.twiss4d().t_rev0
    env["qh_setvalue"] = R.QX + dqx_per_turn * env.ref["t_turn_s"] / t_rev
    line.discard_tracker()
    line.build_tracker(_context=xo.ContextCpu(omp_num_threads=args.threads))

    rec = {k: [] for k in ("turn", "knob", "qx", "qy", "dqx", "dqy", "c_minus", "alive")}
    for turn in range(args.num_turns):
        # twiss at the knob of this turn
        line.enable_time_dependent_vars = False
        line.xcoll.scattering.disable()
        env["t_turn_s"] = turn * t_rev
        try:
            tw = line.twiss(method="6d")
            vals = (tw.qx, tw.qy, tw.dqx, tw.dqy, tw.c_minus)
        except Exception:
            vals = (np.nan,) * 5
        alive = int((np.asarray(part.state) > 0).sum())
        for k, v in zip(rec, (turn, float(env["qh_setvalue"]), *map(float, vals), alive)):
            rec[k].append(v)
        if alive == 0:
            break
        # one turn of tracking
        line.enable_time_dependent_vars = True
        line.xcoll.scattering.enable()
        line.track(particles=part, num_turns=1)
        if turn % 100 == 0:
            print(f"[{name}] turn {turn}: knob {rec['knob'][-1]:.4f} qx {rec['qx'][-1]:.4f} "
                  f"alive {alive}/{n0} ({(time.time() - t_start) / 60:.1f} min)", flush=True)
    line.xcoll.scattering.disable()

    state = np.asarray(part.state)
    keep = state != -999999
    out = dict(orbit=name, label=orbit["label"] if orbit else "No orbit", quad_roll=R.QUAD_ROLL,
               qx_start=R.QX, qy=R.QY, dqx_per_turn=dqx_per_turn, num_turns=args.num_turns,
               num_particles=int(keep.sum()), orbit_rms_x_mm=rms_x, orbit_rms_y_mm=rms_y,
               per_turn=rec,
               at_turn=np.asarray(part.at_turn)[keep].astype(int).tolist(),
               state=state[keep].astype(int).tolist(), delta=np.asarray(part.delta)[keep].tolist(),
               run_time_s=time.time() - t_start)
    out_path(name).write_text(json.dumps(out))
    print(f"[{name}] lost {int((state[keep] <= 0).sum())}/{keep.sum()} in {out['run_time_s'] / 60:.1f} min "
          f"-> {out_path(name).name}")


def plot(name):
    d = json.loads(out_path(name).read_text())
    r = {k: np.asarray(v, dtype=float) for k, v in d["per_turn"].items()}
    # the twiss occasionally returns the tune with a flipped sign close to the integer (3 turns near
    # Q = 20.012 for 19 Aug): the magnitude is right
    r["qx"], r["qy"] = np.abs(r["qx"]), np.abs(r["qy"])
    fig, axs = plt.subplots(3, 1, figsize=(11, 10), sharex=True)
    axs[0].plot(r["turn"], r["knob"], color="k", lw=1.5, label="knob (qh_setvalue)")
    axs[0].plot(r["turn"], r["qx"], color="tab:blue", lw=1.5, label=r"$Q_x$ (6d twiss)")
    axs[0].axhline(20, color="k", ls="--", lw=0.8)
    axs[0].set_ylabel(r"$Q_x$", fontsize=16)
    axs[0].legend(fontsize=12)
    axs[1].plot(r["turn"], (r["qx"] - r["knob"]) * 1e3, color="tab:blue", lw=1.5, label=r"$Q_x$ − knob")
    axs[1].plot(r["turn"], (r["qy"] - d["qy"]) * 1e3, color="tab:orange", lw=1.5, label=r"$Q_y$ − 20.18")
    axs[1].set_ylabel(r"$\Delta Q$ [$10^{-3}$]", fontsize=16)
    axs[1].legend(fontsize=12)
    axs[2].plot(r["turn"], 1 - r["alive"] / d["num_particles"], color="tab:red", lw=2)
    axs[2].set_ylabel(r"$N_\mathrm{lost}/N_\mathrm{tot}$", fontsize=16)
    axs[2].set_xlabel("turn", fontsize=16)
    failed = np.isnan(r["qx"])
    if failed.any():
        t_fail = r["turn"][np.argmax(failed)]
        for ax in axs:
            ax.axvline(t_fail, color="gray", ls=":", lw=1.2)
        axs[0].text(t_fail, axs[0].get_ylim()[1], f" twiss fails from turn {t_fail:.0f}\n (knob "
                    f"{r['knob'][np.argmax(failed)]:.4f})", va="top", fontsize=10, color="gray")
    for ax in axs:
        ax.grid(alpha=0.3)
        ax.tick_params(labelsize=13)
    sec = axs[0].secondary_xaxis("top", functions=(lambda t: d["qx_start"] + d["dqx_per_turn"] * t,
                                                    lambda q: (q - d["qx_start"]) / d["dqx_per_turn"]))
    sec.set_xlabel("knob", fontsize=13)
    axs[0].set_title(R.legend_label(dict(label=d["label"], rms=(d["orbit_rms_x_mm"], d["orbit_rms_y_mm"]))),
                     fontsize=13, pad=30)
    fig.tight_layout()
    R.PLOTS.mkdir(parents=True, exist_ok=True)
    fname = R.PLOTS / f"{R.file_tag(name)}_knob_vs_tune.png"
    fig.savefig(fname, dpi=150)
    plt.close(fig)
    print(f"plot: {fname}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--orbit", default="20260819", help="orbit name ('none': no orbit)")
    ap.add_argument("--plots-only", action="store_true")
    ap.add_argument("--num-particles", type=int, default=R.NUM_PARTICLES)
    ap.add_argument("--num-turns", type=int, default=R.NUM_TURNS)
    ap.add_argument("--dqx", type=float, default=R.DQX_TOTAL)
    ap.add_argument("--threads", type=int, default=12)
    args = ap.parse_args()
    if not args.plots_only:
        run(args.orbit, args)
    plot(args.orbit)


if __name__ == "__main__":
    main()
