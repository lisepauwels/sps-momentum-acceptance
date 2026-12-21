"""
One particle, 6000 turns, for several sextupole roll sets: turn-by-turn x, y at the start of the line.

    python track.py simple 20.13 [n_processes]      # bare machine (sps_inj_q20.json, with its vertical dogleg)
    python track.py real 20.13 [n_processes]        # orbit + quad rolls qr3 of 26 May 2026 + May 2026 errors

RF off, delta = 0, start at x = 3 sigma, y = 0 (relative to the closed orbit). Qy = 20.18, chroma xi = 1.0 / 1.0.
Output: data/<line>_Qx<Qx>.npz (tracking + the size predicted by the formula, see README.md)
"""
import json
import multiprocessing as mp
import sys
import warnings
from pathlib import Path

import numpy as np
import xtrack as xt

warnings.filterwarnings("ignore", category=FutureWarning)

HERE = Path(__file__).resolve().parent
MODEL = HERE.parents[3] / "sps-xsuite-model"
LINES = {"simple": "orbit-model2/sps_inj_q20.json", "real": "orbit-model2/lines/20260526_dpp_0/step3a_q1_qr3.json"}
QY = 20.18
NUM_TURNS = 6000
# (roll set, SCALE); sets from strong to weak in the ranking
JOBS = [("none", 0), ("sr41", 1), ("sr41", 10), ("sr41", 100), ("sr30", 10), ("sr27", 10), ("sr4", 10), ("sr17", 10)]


def load(kind, qx):
    line = xt.load(str(MODEL / LINES[kind]))
    env = line.env
    for cav in line.get_elements_of_type(xt.Cavity)[1]:
        line[cav].voltage = 0
    if kind == "real":
        errors = json.loads((MODEL / "fit_errors/nonlinear_error_models.json").read_text())["models"]["md_20260526"]
        tte = env.elements.get_table()
        for family, etype in [("mba", "RBend"), ("mbb", "RBend"), ("qf", "Quadrupole"), ("qd", "Quadrupole")]:
            knl = np.zeros(6)
            for b, value in errors[family].items():
                knl[int(b[1:]) - 1] = value
            for nn in tte.rows[tte.element_type == etype].rows[f"{family}.*"].name:
                env[nn].knl = knl.copy()
    env["qph_setvalue"] = 1.0
    env["qpv_setvalue"] = 1.0
    line.match(method="4d", verbose=False,
               vary=[xt.VaryList(["kqf0", "kqd0"], step=1e-8), xt.VaryList(["qph_setvalue", "qpv_setvalue"], step=1e-4)],
               targets=[xt.TargetSet(qx=qx, qy=QY, tol=1e-6), xt.TargetSet(dqx=qx, dqy=QY, tol=1e-2)])
    return line


def formula(line, tw, names, theta):
    """Amplitude of the 2Qx line in y at the start of the line, divided by Jx: (2Qx-Qy and 2Qx+Qy, 2Qx-Qy only)."""
    first = {}
    for nn in line.element_names:
        first.setdefault(getattr(line.element_dict[nn], "parent_name", nn), nn)
    at = tw.rows[[first[n] for n in names]]
    k2l = np.array([line.element_dict[n].k2 * line.element_dict[n].length for n in names])
    # vertical kick 3 theta k2L x^2 / 2, of which the part at 2Qx has amplitude 3 theta k2L Jx betx / 2
    kick = 1.5 * theta * k2l * at.betx * np.sqrt(at.bety * tw.bety[0])
    # sum over all previous turns
    r_minus = np.exp(-2j * np.pi * (2 * tw.qx - tw.qy))
    r_plus = np.exp(-2j * np.pi * (2 * tw.qx + tw.qy))
    minus = np.sum(kick * np.exp(2j * np.pi * (2 * at.mux - at.muy))) * r_minus / (1 - r_minus) / 2
    plus = np.sum(kick * np.exp(2j * np.pi * (2 * at.mux + at.muy))) * r_plus / (1 - r_plus) / 2
    return abs(minus - plus), abs(minus)


def track(job):
    name, scale = job
    for n, t in zip(NAMES, scale * THETA[name]):
        line.element_dict[n].rot_s_rad = t
    p = line.build_particles(x_norm=3.0, y_norm=0, nemitt_x=2e-6, nemitt_y=2e-6, method="4d")
    line.track(p, num_turns=NUM_TURNS, turn_by_turn_monitor=True)
    assert p.state[0] > 0, f"{job}: particle lost"
    return line.record_last_track.x[0].copy(), line.record_last_track.y[0].copy()


if __name__ == "__main__":
    kind, qx = sys.argv[1], float(sys.argv[2])
    n_proc = int(sys.argv[3]) if len(sys.argv) > 3 else 4

    line = load(kind, qx)
    tw = line.twiss4d()
    sets = json.loads((HERE.parent / "sext_rolls.json").read_text())
    NAMES = list(sets["sr1"]["rolls"])
    THETA = {k: np.array([sets[k]["rolls"][n] for n in NAMES]) for k, _ in JOBS if k != "none"}
    THETA["none"] = np.zeros(len(NAMES))
    pred = np.array([formula(line, tw, NAMES, s * THETA[k]) for k, s in JOBS])

    line.build_tracker()
    with mp.get_context("fork").Pool(n_proc) as pool:
        xy = pool.map(track, JOBS, chunksize=1)

    out = HERE / "data" / f"{kind}_Qx{qx:.2f}.npz"
    out.parent.mkdir(exist_ok=True)
    np.savez_compressed(out, sets=[k for k, _ in JOBS], scales=[s for _, s in JOBS],
                        x=np.array([a for a, _ in xy]), y=np.array([b for _, b in xy]),
                        formula_per_jx=pred[:, 0], formula_per_jx_minus=pred[:, 1],
                        qx=tw.qx, qy=tw.qy, betx0=tw.betx[0], c_minus=tw.c_minus)
    print(f"saved {out.name}: qx {tw.qx:.4f} qy {tw.qy:.4f} |C-| {tw.c_minus:.5f}")
