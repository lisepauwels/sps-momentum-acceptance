"""
Tune map δ → (Qx, Qy) of one orbit-model configuration, with the machine of scripts/script.py
(multipole errors 'all', shifts/rolls/knobs of the configuration, tune 20.13 / 20.18 and
chroma ξx = ξ + 0.005, ξy = ξ − 0.15 matched in 6d). δ range limited by the closed orbit
reaching the aperture (as for the maps of sps-chromaticity-maps).

Run from studies/orbit_intensity_scans/ (xcoll env):
    python scripts/generate_tune_map.py 20260526/q1__qr2 1.0
    python scripts/generate_tune_map.py 20260526/q1__qr2 1.0 --no-config   # errors only: no shifts, rolls, knobs
Output: results/tune_maps/<date>_<config>/tune_map_Qx..._Qy..._xix..._xiy....npz
        (--no-config: results/tune_maps/errors_only/)
"""
import json
import sys
from pathlib import Path

import numpy as np
import xtrack as xt

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
REPO = STUDY.parents[1]
sys.path.insert(0, str(REPO / "helper_functions" / "tune_diagram_helpers"))
sys.path.insert(0, str(REPO / "helper_functions"))
from aperture_table import build_aperture_table
from tune_diagram import SweepTrajectory

config_id, xi = sys.argv[1], float(sys.argv[2])
apply_config = "--no-config" not in sys.argv[3:]
date, config_name = config_id.split("/")
qx, qy = 20.13, 20.18
xi_x, xi_y = xi + 0.005, xi - 0.15

out_dir = STUDY / "results" / "tune_maps" / (f"{date}_{config_name}" if apply_config else "errors_only")
out = out_dir / f"tune_map_Qx{qx:.3f}_Qy{qy:.3f}_xix{xi_x:.3f}_xiy{xi_y:.3f}.npz"

line = xt.load(STUDY / "data" / "sps_inj_q20.json")
env = line.env

# errors (same as script.py, variant 'all')
tte = env.elements.get_table()
mba = tte.rows[tte.element_type == "RBend"].rows["mba.*"].name
mbb = tte.rows[tte.element_type == "RBend"].rows["mbb.*"].name
qf = tte.rows[tte.element_type == "Quadrupole"].rows["qf.*"].name
qd = tte.rows[tte.element_type == "Quadrupole"].rows["qd.*"].name
env.vars["qph_setvalue"] = 0.0
env.vars["qpv_setvalue"] = 0.0
for nn in mba:
    env[nn].knl = np.array([0., 0., 8.92863062376558e-06, 0., -1.6271899631371554, 0.])
for nn in mbb:
    env[nn].knl = np.array([0., 0., -2.606543641240525e-05, 0., -1.1800693058580867, 0.])
for nn in qf:
    env[nn].knl = np.array([0., 0., 0., 0.025520870077609926, 0., -114.8869977018476])
for nn in qd:
    env[nn].knl = np.array([0., 0., 0., -0.029783873625363777, 0., -749.9978975055122])

# configuration (same as script.py)
cfg = json.load(open(STUDY / "data" / "orbit_configs" / f"{date}.json"))[config_name]
if apply_config:
    for name, (dx, dy) in cfg["shifts"].items():
        line.element_dict[name].shift_x = dx
        line.element_dict[name].shift_y = dy
    for name, roll in cfg["rolls"].items():
        line.element_dict[name].rot_s_rad = roll
    for knob, value in cfg["knobs"].items():
        env.vars[knob] = value

env.vars["qph_setvalue"] = xi_x
env.vars["qpv_setvalue"] = xi_y
line.match(
    method="6d",
    vary=[xt.VaryList(["kqf0", "kqd0"], step=1e-8, tag="quad"),
          xt.VaryList(["qph_setvalue", "qpv_setvalue"], step=1e-4, tag="sext")],
    targets=[xt.TargetSet(qx=qx, qy=qy, tol=1e-6, tag="tune"),
             xt.TargetSet(dqx=xi_x * qx, dqy=xi_y * qy, tol=1e-2, tag="chrom")])
tw = line.twiss()
print(f"config {'applied' if apply_config else 'NOT applied (errors only)'}; orbit rms x {tw.x.std()*1e3:.3f} y {tw.y.std()*1e3:.3f} mm")
print(f"matched: qx {tw.qx:.4f} qy {tw.qy:.4f} dqx {tw.dqx:.3f} dqy {tw.dqy:.3f} c_minus {tw.c_minus:.5f}")

tt_aper = build_aperture_table(line)
d_pos = SweepTrajectory.find_delta_limit(line, +1, tt_aper, max_delta_scan=1.2e-2, n_scan_points=121)
d_neg = SweepTrajectory.find_delta_limit(line, -1, tt_aper, max_delta_scan=1.2e-2, n_scan_points=121)
print(f"delta range [{d_neg:.4g}, {d_pos:.4g}]")
tm = SweepTrajectory.from_twiss_scan(line, delta_range=(d_neg, d_pos), step=2.5e-4, verbose=False).build_map()
out_dir.mkdir(parents=True, exist_ok=True)
tm.save(str(out))
print(f"saved {out}  ({tm})")
