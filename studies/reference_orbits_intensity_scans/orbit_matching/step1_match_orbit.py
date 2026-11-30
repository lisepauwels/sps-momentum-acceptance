"""
Step 1: reproduce the mean orbit of each reference group with quad shifts (as step1 of orbit-model, quads
only): random quad shifts (seed 1, 100 um rms) on top of the doglegs, then the quad shifts and the
momentum offset delta fitted to the measured orbit; tune and chroma (common.GROUPS) re-matched at every
iteration.

    python step1_match_orbit.py [--groups ...]

Reads ../orbit_retrieval/output/group_mean_orbits.csv (copied to output/measured_orbits.csv); groups
without data are skipped.
Output: output/<group>/shift_configs.json, orbit_fit.csv, orbit_summary.csv
"""
import argparse

import numpy as np
import pandas as pd

import common as C
from common import M


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--groups", nargs="+")
    a.add_argument("--reg", type=float, default=1.0, help="regularisation, %% of the largest singular value")
    args = a.parse_args()
    have = C.write_targets()
    groups = args.groups or have
    for g in groups:
        if g not in have:
            print(f"{g}: no measured orbit yet, skipped")
            continue
        opt = C.optics(g)
        out = C.OUTPUT / g
        line = M.load_line()
        m = M.Matcher(line, C.load_target(line, g), opt, args.reg, fit_delta=True)
        print(f"{g}: {len(m.target['H'])} H / {len(m.target['V'])} V BPMs, optics {opt}", flush=True)
        m.response()
        r = m.run(C.QUAD_SEED, None, C.RMS_QUAD_UM, 0.0)
        tw = m.twiss()
        names = m.quads + m.sexts
        total = np.vstack([m.base_q + r["shift_q"] * 1e-6, m.base_s + r["shift_s"] * 1e-6])
        added = np.vstack([r["shift_q"], r["shift_s"]])
        row = dict(date=g, shift_config=C.SHIFT_CONFIG, quad_seed=C.QUAD_SEED, sext_seed=None, delta=r["delta"],
                   res_rms_x_mm=np.sqrt((r["res"]["H"] ** 2).mean()), res_rms_y_mm=np.sqrt((r["res"]["V"] ** 2).mean()),
                   res_max_x_mm=abs(r["res"]["H"]).max(), res_max_y_mm=abs(r["res"]["V"]).max(),
                   quad_rms_x_um=r["shift_q"][:, 0].std(), quad_rms_y_um=r["shift_q"][:, 1].std(),
                   quad_max_x_um=abs(r["shift_q"][:, 0]).max(), quad_max_y_um=abs(r["shift_q"][:, 1]).max(),
                   qx=tw.qx, qy=tw.qy, dqx=tw.dqx, dqy=tw.dqy, c_minus=tw.c_minus)
        cfg = dict(date=g, shift_config=C.SHIFT_CONFIG, quad_seed=C.QUAD_SEED, sext_seed=None, optics=opt,
                   delta=r["delta"], settings=dict(rms_quad_um=C.RMS_QUAD_UM, reg=args.reg, fit_delta=True),
                   knobs={k: float(line.vv[k]) for k in M.KNOBS},
                   shifts={n: list(map(float, v)) for n, v in zip(names, total)},
                   added_shifts_um={n: list(map(float, v)) for n, v in zip(names, added)},
                   summary={k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in row.items()})
        M.write_json(out / "shift_configs.json", {C.SHIFT_CONFIG: cfg})
        fits = [m.target[p][["plane", "channel_name", "element", "s_m", "mean_mm"]].assign(
            shift_config=C.SHIFT_CONFIG, model_mm=r["model"][p], residual_mm=r["res"][p]) for p in "HV"]
        pd.concat(fits).to_csv(out / "orbit_fit.csv", index=False)
        pd.DataFrame([row]).to_csv(out / "orbit_summary.csv", index=False)
        print(pd.DataFrame([row]).round(5).T.to_string(), flush=True)


if __name__ == "__main__":
    main()
