import numpy as np
from pathlib import Path
import sys
import json

import xobjects as xo
import xtrack as xt
import xpart as xp
import xobjects as xo
import xcoll as xc


line = xt.load('data/sps_inj_q20.json')
env = line.env

# Arguments: <date>/<config> xi plane,  e.g.  20260819/q1_s4__qr2_sr2 0.5 DPpos
config_id = str(sys.argv[1])
date, config_name = config_id.split('/')
xi = float(sys.argv[2])
xi_x = xi + 0.005
xi_y = xi - 0.15
qx = 20.13
qy = 20.18

plane = str(sys.argv[3])
if plane not in ['DPpos', 'DPneg']:
    raise ValueError("Plane must be either 'DPpos' or 'DPneg'.")

# Fixed parameters
error_variants = {
    'dipole_b3' : [0, 0, 1, 0, 0, 0],
    'dipole_b5' : [0, 0, 0, 0, 1, 0],
    'dipole_b3b5': [0, 0, 1, 0, 1, 0],
    'quadrupole_b4': [0, 0, 0, 1, 0, 0],
    'quadrupole_b6': [0, 0, 0, 0, 0, 1],
    'quadrupole_b4b6': [0, 0, 0, 1, 0, 1],
    'dipole_b3_quadrupole_b4': [0, 0, 1, 1, 0, 0],
    'all': [0, 0, 1, 1, 1, 1]
}
error_variant_name = 'all'

#Context and parameters
context = xo.ContextCpu()

num_particles  = 2000
sweep = 3000
sweep = -abs(sweep) if plane == 'DPpos' else abs(sweep)
num_turns = 6000
nemitt_x = 2e-6
nemitt_y = 2e-6
sigma_z = 0.224
sweep_per_turn = sweep/num_turns

#Install errors
b1, b2, b3, b4, b5, b6 = error_variants[error_variant_name]
tte = env.elements.get_table()
mask_rbends = tte.element_type == 'RBend'
mask_quads = tte.element_type == 'Quadrupole'
mask_sextupoles = tte.element_type == 'Sextupole'

mba = tte.rows[mask_rbends].rows['mba.*'].name
mbb = tte.rows[mask_rbends].rows['mbb.*'].name
qf = tte.rows[mask_quads].rows['qf.*'].name
qd = tte.rows[mask_quads].rows['qd.*'].name
lsf = tte.rows[mask_sextupoles].rows['lsf.*'].name
lsd = tte.rows[mask_sextupoles].rows['lsd.*'].name

env.vars['qph_setvalue'] = 0.0
env.vars['qpv_setvalue'] = 0.0

for nn in mba:
    env[nn].knl = np.array([b1*0., b2*0., b3*8.92863062376558e-06,   b4*0.,       b5*-1.6271899631371554,  b6*0.])
for nn in mbb:
    env[nn].knl = np.array([b1*0., b2*0., b3*-2.606543641240525e-05,  b4*0.,       b5*-1.1800693058580867,  b6*0.])
for nn in qf:
    env[nn].knl = np.array([b1*0., b2*0., b3*0.,        b4*0.025520870077609926,  b5*0.,     b6*-114.8869977018476])
for nn in qd:
    env[nn].knl = np.array([b1*0., b2*0., b3*0.,        b4*-0.029783873625363777, b5*0.,     b6*-749.9978975055122])

# Orbit-model configuration (sps-xsuite-model/orbit-model, output/<date>/configs.json):
# shifts [m] of the 216 main quads and 108 powered sextupoles are TOTALS (doglegs included): set, never add;
# rolls [rad] (rot_s_rad) of quads/sextupoles; sliced sextupoles carry them on their parent element.
# The knobs (tune/chroma of that day) are set too, but tune and chroma are re-matched below.
cfg = json.load(open(f'data/orbit_configs/{date}.json'))[config_name]
missing = [n for n in list(cfg['shifts']) + list(cfg['rolls']) if n not in line.element_dict]
if missing:
    raise KeyError(f"{len(missing)} elements of {config_id} not in the line, e.g. {missing[:5]}")
for name, (dx, dy) in cfg['shifts'].items():
    line.element_dict[name].shift_x = dx
    line.element_dict[name].shift_y = dy
for name, roll in cfg['rolls'].items():
    line.element_dict[name].rot_s_rad = roll
for knob, value in cfg['knobs'].items():
    env.vars[knob] = value
tw_cfg = line.twiss4d()
print(f"Config {config_id}: {len(cfg['shifts'])} shifts, {len(cfg['rolls'])} rolls; "
      f"qx {tw_cfg.qx:.4f} qy {tw_cfg.qy:.4f} c_minus {tw_cfg.c_minus:.5f} "
      f"orbit rms x {tw_cfg.x.std()*1e3:.2f} y {tw_cfg.y.std()*1e3:.2f} mm")


#Matching tune and chroma for error variant
env.vars['qph_setvalue'] = xi_x
env.vars['qpv_setvalue'] = xi_y
opt = line.match(
    method='6d', # <- passed to twiss
    vary=[
        xt.VaryList(['kqf0', 'kqd0'], step=1e-8, tag='quad'),
        xt.VaryList(['qph_setvalue', 'qpv_setvalue'], step=1e-4, tag='sext'),
    ],
    targets = [
        xt.TargetSet(qx=qx, qy=qy, tol=1e-6, tag='tune'),
        xt.TargetSet(dqx=xi_x*qx, dqy=xi_y*qy, tol=1e-2, tag='chrom'),
    ])

# Optics of the matched machine (before the TIDP and the RF sweep), saved with the results
tw_match = line.twiss()
optics_matched = {'qx': float(tw_match.qx), 'qy': float(tw_match.qy),
                  'dqx': float(tw_match.dqx), 'dqy': float(tw_match.dqy),
                  'c_minus': float(tw_match.c_minus),
                  'orbit_rms_x_mm': float(tw_match.x.std() * 1e3), 'orbit_rms_y_mm': float(tw_match.y.std() * 1e3)}
print("Matched optics:", optics_matched)


#Installing TIDP
tidp_ap_tot = 147e-3  # m (147 mm)
block_mvt = 29e-3     # m (29 mm)

line.discard_tracker()
tidp = xc.EverestCollimator(length=4.3, material=xc.materials.CarbonFibreComposite, jaw_L= tidp_ap_tot/2 + block_mvt, jaw_R = -tidp_ap_tot/2 + block_mvt)
line.xcoll.collimators.install(names=['tidp.11434'], elements=[tidp])

line.build_tracker()

#particles
part = xp.generate_matched_gaussian_bunch(nemitt_x=nemitt_x,
                                          nemitt_y=nemitt_y,
                                          sigma_z=sigma_z, num_particles=num_particles, line=line)

rf_sweep = xc.RFSweep(line)
sweep_per_turn = -abs(sweep_per_turn) if plane == 'DPpos' else abs(sweep_per_turn)
rf_sweep.prepare(sweep_per_turn=sweep_per_turn)
rf_sweep.info()

# Track during RF sweep:
line.xcoll.scattering.enable()
line.track(particles=part, num_turns=num_turns, time=True, with_progress=5)
line.xcoll.scattering.disable()
print(f"Done sweeping RF in {line.time_last_track:.1f}s.")

# Save results
dico = {'config': config_id,
        'xi': xi, 'qx': qx, 'qy': qy, 'plane': plane,
        'optics_matched': optics_matched,
        'sweep_per_turn': sweep_per_turn,
        'at_turn' : part.at_turn.copy().tolist()}

filename = f'death_turns_{date}_{config_name}_xi_{xi}_tune_{qx}_{qy}_{plane}.json'

with open(filename, 'w') as fid:
    json.dump(dico, fid, indent=4)