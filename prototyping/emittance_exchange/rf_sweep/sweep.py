"""
RF sweep of one bunch with one sextupole roll set, on several cores. Same machine and sweep as ../02_rf_sweep.ipynb.

    python sweep.py sr41 100 [--plane DPneg] [--qx 20.13] [--qy 20.18] [--xix 1.0] [--xiy 1.0] [--slow -1e-3 -2.5e-3 4] [--particles 100] [--turns 6000] [--procs 6]

May 2026 line (orbit, quad rolls qr3) + May 2026 errors, 20.13 / 20.18 by default, RF sweep of --hz-per-turn (0.5: 3000 Hz in 6000 turns).
Output: data/<set>_x<scale>_<plane>[_Qx<qx>_Qy<qy>]_xix<xix>_xiy<xiy>[_<speed>Hz][_slow<D1>_<D2>_<factor>x].npz: x, px, y, py, zeta, delta, alive (particle, turn) next to the sextupole with the
largest roll, and closed orbit + W matrix there against delta (to normalise in the analysis).
"""
import argparse
import json
import multiprocessing as mp
import warnings
from pathlib import Path

import numpy as np
import xcoll as xc
import xpart as xp
import xtrack as xt

warnings.filterwarnings("ignore", category=FutureWarning)

HERE = Path(__file__).resolve().parent
MODEL = HERE.parents[3] / "sps-xsuite-model"
COORDS = ["x", "px", "y", "py", "zeta", "delta"]


def build(rolls, scale, XI_X=1.0, XI_Y=1.0, QX=20.13, QY=20.18):
    line = xt.load(str(MODEL / "orbit-model2/lines/20260526_dpp_0/step3a_q1_qr3.json"))
    env = line.env
    for cav in line.get_elements_of_type(xt.Cavity)[1]:
        line[cav].frequency = 200e6
        line[cav].lag = 180
        line[cav].voltage = 0
    line["actcse.31632"].voltage = 3.0e6

    errors = json.loads((MODEL / "fit_errors/nonlinear_error_models.json").read_text())["models"]["md_20260526"]
    tte = env.elements.get_table()
    for family, etype in [("mba", "RBend"), ("mbb", "RBend"), ("qf", "Quadrupole"), ("qd", "Quadrupole")]:
        knl = np.zeros(6)
        for b, value in errors[family].items():
            knl[int(b[1:]) - 1] = value
        for nn in tte.rows[tte.element_type == etype].rows[f"{family}.*"].name:
            env[nn].knl = knl.copy()

    for name, roll in rolls.items():
        line.element_dict[name].rot_s_rad = scale * roll
    env["qph_setvalue"] = XI_X
    env["qpv_setvalue"] = XI_Y
    line.match(method="6d", verbose=False,
               vary=[xt.VaryList(["kqf0", "kqd0"], step=1e-8), xt.VaryList(["qph_setvalue", "qpv_setvalue"], step=1e-4)],
               targets=[xt.TargetSet(qx=QX, qy=QY, tol=1e-6), xt.TargetSet(dqx=XI_X*QX, dqy=XI_Y*QY, tol=1e-2)])
    return line


def optics_vs_delta(line, location, deltas):
    """Closed orbit and W matrix (4d) at the monitor against delta; deltas without a stable solution are left out"""
    out = []
    for delta in deltas:
        try:
            tw = line.twiss4d(delta0=delta)
        except Exception as err:
            print(f"no twiss at delta = {delta:.2e}: {type(err).__name__}", flush=True)
            continue
        i = list(tw.name).index(location)
        out.append((delta, tw.qx, tw.qy, [tw.x[i], tw.px[i], tw.y[i], tw.py[i]], tw.W_matrix[i][:4, :4]))
    return [np.array(v) for v in zip(*out)]


def track(idx):
    p = bunch.filter(np.isin(bunch.particle_id, idx))
    monitor = line["monitor_sext"]
    line.xcoll.scattering.enable()
    line.track(particles=p, num_turns=args.turns)
    line.xcoll.scattering.disable()
    row = np.asarray(idx)     # the monitor stores particle_id = i in row i
    data = {k: np.asarray(getattr(monitor, k))[row].astype(np.float32) for k in COORDS}
    return idx, data, (np.asarray(monitor.state)[row] > 0)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("set")
    a.add_argument("scale", type=float)
    a.add_argument("--plane", choices=["DPneg", "DPpos"], default="DPneg")
    a.add_argument("--qx", type=float, default=20.13)
    a.add_argument("--qy", type=float, default=20.18)
    a.add_argument("--xix", type=float, default=1.0)
    a.add_argument("--xiy", type=float, default=1.0)
    a.add_argument("--hz-per-turn", type=float, default=0.5, help="16 June 2025 MD: 0.0312")
    a.add_argument("--slow", type=float, nargs=3, metavar=("D1", "D2", "FACTOR"), help="FACTOR times slower between delta D1 and D2, e.g. -1e-3 -2.5e-3 4")
    a.add_argument("--particles", type=int, default=100)
    a.add_argument("--turns", type=int, default=6000)
    a.add_argument("--procs", type=int, default=6)
    a.add_argument("--seed", type=int, default=1)
    a.add_argument("--out", type=Path, default=HERE / "data")
    args = a.parse_args()

    rolls = json.loads((HERE.parent / "sext_rolls.json").read_text())[args.set]["rolls"]
    line = build(rolls, args.scale, args.xix, args.xiy, args.qx, args.qy)
    tw = line.twiss(method="6d")
    print(f"qx {tw.qx:.5f} qy {tw.qy:.5f} dqx {tw.dqx:.2f} dqy {tw.dqy:.2f} |C-| {tw.c_minus:.5f}", flush=True)

    largest = max(rolls, key=lambda n: abs(rolls[n]))
    location = next(nn for nn in line.element_names if getattr(line.element_dict[nn], "parent_name", nn) == largest)
    sign = 1 if args.plane == "DPneg" else -1        # f up -> delta down
    deltas = -sign * np.arange(-2.5e-3, 7.1e-3 if sign > 0 else 9.6e-3, 2.5e-4)
    optics = optics_vs_delta(line, location, np.sort(deltas))

    np.random.seed(args.seed)
    line.discard_tracker()
    line.insert("monitor_sext", obj=xt.ParticlesMonitor(start_at_turn=0, stop_at_turn=args.turns,
                                                        num_particles=args.particles), at=f"{location}@start")
    tidp_ap_tot, block_mvt = 147e-3, 29e-3
    tidp = xc.EverestCollimator(length=4.3, material=xc.materials.CarbonFibreComposite,
                                jaw_L=tidp_ap_tot/2 + block_mvt, jaw_R=-tidp_ap_tot/2 + block_mvt)
    line.xcoll.collimators.install(names=["tidp.11434"], elements=[tidp])
    line.build_tracker()
    bunch = xp.generate_matched_gaussian_bunch(nemitt_x=2e-6, nemitt_y=2e-6, sigma_z=0.224,
                                               num_particles=args.particles, line=line)
    beta_gamma = float(bunch.beta0[0] * bunch.gamma0[0])
    sweep = xc.RFSweep(line)
    sweep.prepare(sweep_per_turn=sign * args.hz_per_turn)
    hz_to_delta = -1 / (sweep.f_RF * tw.beta0**2 * tw.slip_factor)
    turns = np.arange(args.turns + 1)
    df = sign * args.hz_per_turn * turns                    # RF frequency shift against turn
    if args.slow:                                           # piecewise linear: fast, slow between D1 and D2, fast
        f1, f2 = [(d - tw.delta[0]) / hz_to_delta for d in args.slow[:2]]
        n1 = f1 / (sign * args.hz_per_turn)
        n2 = n1 + (f2 - f1) / (sign * args.hz_per_turn) * args.slow[2]
        assert 0 < n1 < n2, "D1 and D2 must lie on the side of the sweep, D1 first"
        end = max(args.turns + 1, n2 + 1)
        knots = np.array([0, n1, n2, end])
        df_knots = np.array([0, f1, f2, f2 + sign * args.hz_per_turn * (end - n2)])
        df = np.interp(turns, knots, df_knots)
        t_rev = sweep.tw.t_rev0
        line.env.functions["df_slow"] = xt.FunctionPieceWiseLinear(x=knots * t_rev, y=df_knots)
        line.env["rf_sweep_df"] = f"df_slow(t_turn_s + {t_rev})"        # + 1 turn, as in RFSweep
        print(f"slow part: turn {n1:.0f} to {n2:.0f}", flush=True)
    delta_sweep = tw.delta[0] + hz_to_delta * df[:-1]

    chunks = np.array_split(np.arange(args.particles), args.procs)
    with mp.get_context("fork").Pool(args.procs) as pool:
        res = pool.map(track, chunks, chunksize=1)

    data = {k: np.zeros((args.particles, args.turns), dtype=np.float32) for k in COORDS}
    alive = np.zeros((args.particles, args.turns), dtype=bool)
    for idx, d, al in res:
        for k in COORDS:
            data[k][idx] = d[k]
        alive[idx] = al
    args.out.mkdir(parents=True, exist_ok=True)
    speed = "" if args.hz_per_turn == 0.5 else f"_{args.hz_per_turn:g}Hz"
    speed += "_slow{:g}_{:g}_{:g}x".format(*args.slow) if args.slow else ""
    tunes = "" if (args.qx, args.qy) == (20.13, 20.18) else f"_Qx{args.qx:g}_Qy{args.qy:g}"
    out = args.out / f"{args.set}_x{args.scale:g}_{args.plane}{tunes}_xix{args.xix:g}_xiy{args.xiy:g}{speed}.npz"
    np.savez_compressed(out, **data, alive=alive, delta_sweep=delta_sweep, monitor_at=location, sweep_hz_per_turn=sign * args.hz_per_turn,
                        beta_gamma=beta_gamma, seed=args.seed, scale=args.scale, roll_set=args.set,
                        qx=args.qx, qy=args.qy, xi_x=args.xix, xi_y=args.xiy, delta0=tw.delta[0], eta=tw.slip_factor, beta0=tw.beta0, opt_delta=optics[0], opt_qx=optics[1], opt_qy=optics[2],
                        opt_co=optics[3], opt_W=optics[4])
    print(f"saved {out.name}: {alive[:, -1].sum()} of {args.particles} alive at the end, delta mean first/last "
          f"{data['delta'][alive[:, 0], 0].mean():.2e}/"
          f"{data['delta'][alive[:, -1], -1].mean() if alive[:, -1].any() else np.nan:.2e}", flush=True)
