"""
Step 3: orbit and coupling of every configuration (as step5 of orbit-model).

Per configuration (twiss4d at the configuration's delta, coupling_edw_teng=True): residual (measured -
model) at the BPMs, model orbit rms/std at the BPMs and over the ring, orbit change from the rolls,
tunes and chroma (not re-matched after the rolls), |C-| (xsuite c_minus, 4|dQ|<|f1001|>, and with --cta
a closest tune approach scan), f1001(s). Also |C-| of the line with the doglegs only (no added shift),
matched to the group's tune and chroma.

    python step3_analyse.py [--groups ...] [--cta]

Output: output/<group>/analysis.csv, f1001.npz, model_orbits.csv
"""
import argparse

import numpy as np
import pandas as pd

import common as C
from common import M


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--groups", nargs="+")
    a.add_argument("--cta", action="store_true", help="also |C-| from a closest tune approach scan (slow)")
    args = a.parse_args()
    for g in args.groups or C.available_groups():
        path = C.OUTPUT / g / "configs.json"
        if not path.exists():
            print(f"{g}: run steps 1 and 2 first")
            continue
        configs = M.read_json(path)
        line = M.load_line()
        target = C.load_target(line, g)
        # doglegs only, matched to the group's optics
        M.Matcher(line, target, C.optics(g))
        cminus_doglegs = line.twiss4d().c_minus
        meas = {p: target[p].mean_mm.to_numpy() for p in "HV"}
        rolled = M.main_quads(line) + M.powered_sexts(line)
        rows, f1001, orbits, ref, direction, s = [], {}, [], None, None, None
        for name, c in configs.items():
            M.apply_config(line, c, reset_rolls=rolled)
            tw = line.twiss4d(delta0=c["delta"], coupling_edw_teng=True)
            o = M.bpm_orbit(tw, target)
            if c["quad_roll"] is None:
                ref = o
            r0 = ref if ref is not None else o
            split = tw.qx % 1 - tw.qy % 1
            row = dict(date=g, config=name, shift_config=c["shift_config"], quad_roll=c["quad_roll"] or "",
                       sext_roll="", delta=c["delta"], qx=tw.qx, qy=tw.qy, dqx=tw.dqx, dqy=tw.dqy)
            for p, x in (("H", "x"), ("V", "y")):
                res, d = meas[p] - o[p], o[p] - r0[p]
                row |= {f"res_rms_{x}_mm": np.sqrt(np.mean(res**2)), f"res_max_{x}_mm": abs(res).max(),
                        f"model_rms_{x}_bpm_mm": np.sqrt(np.mean(o[p] ** 2)), f"model_rms_{x}_ring_mm": np.sqrt(np.mean(tw[x] ** 2)) * 1e3,
                        f"model_max_{x}_ring_mm": abs(tw[x]).max() * 1e3, f"model_std_{x}_ring_mm": np.std(tw[x]) * 1e3,
                        f"roll_orbit_change_rms_{x}_mm": np.sqrt(np.mean(d**2))}
                orbits.append(target[p][["plane", "channel_name", "s_m", "mean_mm"]].assign(config=name, model_mm=o[p]))
            row |= dict(cminus_xsuite=tw.c_minus, cminus_f1001=4 * abs(split) * np.abs(tw.f1001).mean(),
                        f1001_mean=np.abs(tw.f1001).mean(), cminus_doglegs=cminus_doglegs)
            if args.cta:
                if direction is None:
                    direction = M.tune_difference_direction(line, c["delta"])
                row["cminus_cta"] = M.closest_tune_approach(line, direction, split, c["delta"])[0]
            rows.append(row)
            f1001[name], s = tw.f1001, tw.s
            print(g, {k: (round(v, 5) if isinstance(v, float) else v) for k, v in row.items()
                      if k in ("config", "res_rms_x_mm", "res_rms_y_mm", "cminus_xsuite", "cminus_cta", "qx", "qy")}, flush=True)
        pd.DataFrame(rows).to_csv(C.OUTPUT / g / "analysis.csv", index=False)
        pd.concat(orbits).to_csv(C.OUTPUT / g / "model_orbits.csv", index=False)
        np.savez(C.OUTPUT / g / "f1001.npz", s=s, **f1001)


if __name__ == "__main__":
    main()
