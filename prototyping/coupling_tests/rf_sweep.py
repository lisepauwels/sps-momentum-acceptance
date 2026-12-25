from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import xcoll as xc
import xobjects as xo
import xpart as xp
import xtrack as xt

from sps_orbit_distortion import generate_orbit, get_baseline_twiss, get_bpms

DEFAULT_LINE_PATH = Path(__file__).with_name("sps_with_aperture_inj_q20.json")
OCTUPOLE_SETTINGS = {
    "default": {"kof": 0.0, "kod": 0.0},
    "flattening_nl_chroma": {
        "kof": -0.3338346838936089,
        "kod": -0.4496110811154851,
    },
    "q2_zero": {
        "kof": -0.08757553271408178,
        "kod": -0.19529132642170213,
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run one RF sweep for one orbit seed and save death turns."
    )
    parser.add_argument("--plane", choices=("DPpos", "DPneg"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--line-path", default=str(DEFAULT_LINE_PATH))
    parser.add_argument(
        "--octupole-setting",
        choices=tuple(OCTUPOLE_SETTINGS),
        default="default",
    )
    parser.add_argument("--xi-x", type=float, default=0.505)
    parser.add_argument("--xi-y", type=float, default=0.35)
    parser.add_argument("--qx", type=float, default=20.13)
    parser.add_argument("--qy", type=float, default=20.18)
    parser.add_argument("--target-rms-x", type=float, default=2.5e-3)
    parser.add_argument("--target-rms-y", type=float, default=1.9e-3)
    parser.add_argument("--orbit-iters", type=int, default=8)
    parser.add_argument("--num-particles", type=int, default=1000)
    parser.add_argument("--num-turns", type=int, default=6000)
    parser.add_argument("--sweep", type=float, default=6000.0)
    parser.add_argument("--nemitt-x", type=float, default=2e-6)
    parser.add_argument("--nemitt-y", type=float, default=2e-6)
    parser.add_argument("--sigma-z", type=float, default=0.224)
    return parser.parse_args()


def prepare_line(
    line_path: str,
    xi_x: float = 0.505,
    xi_y: float = 0.35,
    qx: float = 20.13,
    qy: float = 20.18,
) -> tuple[xt.Line, xt.Environment]:
    line = xt.load(line_path)
    env = line.env

    [b1, b2, b3, b4, b5, b6] = [0, 0, 1, 1, 1, 1]
    tte = env.elements.get_table()
    mask_rbends = tte.element_type == "RBend"
    mask_quads = tte.element_type == "Quadrupole"
    mask_sextupoles = tte.element_type == "Sextupole"

    mba = tte.rows[mask_rbends].rows["mba.*"].name
    mbb = tte.rows[mask_rbends].rows["mbb.*"].name
    qf = tte.rows[mask_quads].rows["qf.*"].name
    qd = tte.rows[mask_quads].rows["qd.*"].name
    lsf = tte.rows[mask_sextupoles].rows["lsf.*"].name
    lsd = tte.rows[mask_sextupoles].rows["lsd.*"].name

    for nn in mba:
        env[nn].knl = np.array([b1 * 0.0, b2 * 0.0, b3 * 8.92863062376558e-06, b4 * 0.0, b5 * -1.6271899631371554, b6 * 0.0])
    for nn in mbb:
        env[nn].knl = np.array([b1 * 0.0, b2 * 0.0, b3 * -2.606543641240525e-05, b4 * 0.0, b5 * -1.1800693058580867, b6 * 0.0])
    for nn in qf:
        env[nn].knl = np.array([b1 * 0.0, b2 * 0.0, b3 * 0.0, b4 * 0.025520870077609926, b5 * 0.0, b6 * -114.8869977018476])
    for nn in qd:
        env[nn].knl = np.array([b1 * 0.0, b2 * 0.0, b3 * 0.0, b4 * -0.029783873625363777, b5 * 0.0, b6 * -749.9978975055122])

    env.vars["qph_setvalue"] = xi_x
    env.vars["qpv_setvalue"] = xi_y
    line.match(
        method="6d",
        vary=[
            xt.VaryList(["kqf0", "kqd0"], step=1e-8, tag="quad"),
            xt.VaryList(["qph_setvalue", "qpv_setvalue"], step=1e-4, tag="sext"),
        ],
        targets=[
            xt.TargetSet(qx=qx, qy=qy, tol=1e-6, tag="tune"),
            xt.TargetSet(dqx=xi_x * qx, dqy=xi_y * qy, tol=1e-2, tag="chrom"),
        ],
    )

    env["kof"] = 0.0
    env["kod"] = 0.0
    lofs = tte.rows[tte.element_type == "Octupole"].rows["lof.*"].name
    lods = tte.rows[tte.element_type == "Octupole"].rows["lod.*"].name

    for nn in lofs:
        env[nn].k3 = "kof"
    for nn in lods:
        env[nn].k3 = "kod"

    return line, env


def apply_orbit_seed(
    line: xt.Line,
    seed: int,
    target_rms_x: float,
    target_rms_y: float,
    orbit_iters: int,
) -> dict[str, float]:
    quads = line.get_elements_of_type(xt.Quadrupole)[1]
    bpms_h, bpms_v = get_bpms(line)
    tw0 = get_baseline_twiss(line, quads)
    results, _ = generate_orbit(
        line=line,
        quads=quads,
        bpms_h=bpms_h,
        bpms_v=bpms_v,
        tw0=tw0,
        seeds=[seed],
        target_rms_x=target_rms_x,
        target_rms_y=target_rms_y,
        n_iter=orbit_iters,
    )
    return results[seed]


def apply_octupole_setting(env: xt.Environment, setting_name: str) -> dict[str, float]:
    setting = OCTUPOLE_SETTINGS[setting_name]
    env["kof"] = float(setting["kof"])
    env["kod"] = float(setting["kod"])
    return {"kof": float(setting["kof"]), "kod": float(setting["kod"])}


def install_tidp(line: xt.Line) -> None:
    tidp_ap_tot = 147e-3  # m (147 mm)
    block_mvt = 29e-3     # m (29 mm)

    line.discard_tracker()
    tidp = xc.EverestCollimator(
        length=4.3,
        material=xc.materials.CarbonFibreComposite,
        jaw_L=tidp_ap_tot / 2 + block_mvt,
        jaw_R=-tidp_ap_tot / 2 + block_mvt,
    )
    line.xcoll.collimators.install(names=["tidp.11434"], elements=[tidp])
    line.build_tracker()


def build_particles(
    line: xt.Line,
    num_particles: int,
    nemitt_x: float,
    nemitt_y: float,
    sigma_z: float,
) -> xp.Particles:
    return xp.generate_matched_gaussian_bunch(
        nemitt_x=nemitt_x,
        nemitt_y=nemitt_y,
        sigma_z=sigma_z,
        num_particles=num_particles,
        line=line,
    )


def main() -> None:
    args = parse_args()
    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else Path(__file__).with_name("results_sweeps")
        / args.octupole_setting
        / f"{args.plane}_seed{args.seed}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    line, env = prepare_line(
        line_path=args.line_path,
        xi_x=args.xi_x,
        xi_y=args.xi_y,
        qx=args.qx,
        qy=args.qy,
    )
    octupole_values = apply_octupole_setting(env, args.octupole_setting)
    orbit_result = apply_orbit_seed(
        line=line,
        seed=args.seed,
        target_rms_x=args.target_rms_x,
        target_rms_y=args.target_rms_y,
        orbit_iters=args.orbit_iters,
    )
    install_tidp(line)

    _context = xo.ContextCpu()
    part = build_particles(
        line=line,
        num_particles=args.num_particles,
        nemitt_x=args.nemitt_x,
        nemitt_y=args.nemitt_y,
        sigma_z=args.sigma_z,
    )

    line.discard_tracker()
    line.build_tracker(_context=xo.ContextCpu(omp_num_threads="12"))

    sweep = -abs(args.sweep) if args.plane == "DPpos" else abs(args.sweep)
    sweep_per_turn = sweep / args.num_turns
    rf_sweep = xc.RFSweep(line)
    rf_sweep.prepare(sweep_per_turn=sweep_per_turn)
    rf_sweep.info()

    line.xcoll.scattering.enable()
    line.track(particles=part, num_turns=args.num_turns, time=True, with_progress=5)
    line.xcoll.scattering.disable()
    print(f"Done sweeping RF in {line.time_last_track:.1f}s.")

    death_turns = {
        "plane": args.plane,
        "seed": args.seed,
        "sweep_per_turn": sweep_per_turn,
        "num_turns": args.num_turns,
        "num_particles": args.num_particles,
        "at_turn": part.at_turn.copy().tolist(),
    }
    with (output_dir / "death_turns.json").open("w", encoding="utf-8") as fid:
        json.dump(death_turns, fid, indent=2)

    run_config = {
        "plane": args.plane,
        "seed": args.seed,
        "octupole_setting": args.octupole_setting,
        "octupole_values": octupole_values,
        "line_path": str(Path(args.line_path).resolve()),
        "qx": args.qx,
        "qy": args.qy,
        "xi_x": args.xi_x,
        "xi_y": args.xi_y,
        "target_rms_x": args.target_rms_x,
        "target_rms_y": args.target_rms_y,
        "orbit_result": orbit_result,
        "num_particles": args.num_particles,
        "num_turns": args.num_turns,
        "sweep": sweep,
        "sweep_per_turn": sweep_per_turn,
        "nemitt_x": args.nemitt_x,
        "nemitt_y": args.nemitt_y,
        "sigma_z": args.sigma_z,
    }
    with (output_dir / "run_config.json").open("w", encoding="utf-8") as fid:
        json.dump(run_config, fid, indent=2)

    print(f"Saved outputs in {output_dir}")


if __name__ == "__main__":
    main()
