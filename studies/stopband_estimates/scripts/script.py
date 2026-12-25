import numpy as np
import sys
import json

import xobjects as xo
import xtrack as xt
import xpart as xp
import xcoll as xc


# Arguments: <case> <sweep>,  e.g.  20260819_static_instability qy3
case = str(sys.argv[1])
sweep_name = str(sys.argv[2])

# Line of orbit-model2 (sps-xsuite-model/orbit-model2/lines/<case>/step3a_q1_qr2.json): operational correctors,
# quad shifts fitted to the measured orbit, quad rolls qr2 (fitted on 19 Aug 2026 to |C-| = 8.0e-3).
# 'none': the bare line sps_inj_q20.json, the same rolls added below.
line = xt.load(f'data/lines/{case}.json')
env = line.env

# Sweeps: knob, start, end, resonance. Same rate for all: 0.13 / 3000 turns
qx = 20.13
qy = 20.18
sweeps = {
    'qx0': ('qh_setvalue', qx, 20.0, 20.0),                 # Qx = 20
    'qy0': ('qv_setvalue', qy, 20.0, 20.0),                 # Qy = 20
    'qx4': ('qh_setvalue', qx, 20.26, 20.25),               # 4 Qx = 81, ends 0.01 past it
    'qy3': ('qv_setvalue', qy, 20 + 1/3 + 0.01, 20 + 1/3),  # 3 Qy = 61, ends 0.01 past it
}
knob, q_start, q_end, resonance = sweeps[sweep_name]
rate = 0.13 / 3000
num_turns = int(round(abs(q_end - q_start) / rate))
dq_per_turn = (q_end - q_start) / num_turns

# Fixed parameters
xi_x = 0.505
xi_y = 0.300
num_particles = 2000
nemitt_x = 2e-6
nemitt_y = 2e-6
sigma_z = 0.224

# RF: only actcse.31632, 3 MV, 200 MHz
_, cavity_names = line.get_elements_of_type(xt.Cavity)
for cav in cavity_names:
    line[cav].frequency = 200e6
    line[cav].lag = 180
    line[cav].voltage = 0
line['actcse.31632'].voltage = 3.0e6

# Errors: May 2026 fitted multipoles (knl overwritten)
tte = env.elements.get_table()
mask_rbends = tte.element_type == 'RBend'
mask_quads = tte.element_type == 'Quadrupole'
mba = tte.rows[mask_rbends].rows['mba.*'].name
mbb = tte.rows[mask_rbends].rows['mbb.*'].name
qf = tte.rows[mask_quads].rows['qf.*'].name
qd = tte.rows[mask_quads].rows['qd.*'].name
for nn in mba:
    env[nn].knl = np.array([0., 0., 8.92863062376558e-06, 0., -1.6271899631371554, 0.])
for nn in mbb:
    env[nn].knl = np.array([0., 0., -2.606543641240525e-05, 0., -1.1800693058580867, 0.])
for nn in qf:
    env[nn].knl = np.array([0., 0., 0., 0.025520870077609926, 0., -114.8869977018476])
for nn in qd:
    env[nn].knl = np.array([0., 0., 0., -0.029783873625363777, 0., -749.9978975055122])

# No orbit: rolls only (the orbit-model2 lines have them already)
if case == 'none':
    rolls = json.load(open('data/quad_rolls_20260819.json'))['qr2']['rolls']
    for name, roll in rolls.items():
        line.element_dict[name].rot_s_rad = roll

# Matching tune and chroma (the case's own optics and fitted delta are not used)
env['qph_setvalue'] = 0.0
env['qpv_setvalue'] = 0.0
opt = line.match(
    method='6d',
    vary=[
        xt.VaryList(['kqf0', 'kqd0'], step=1e-8, tag='quad'),
        xt.VaryList(['qph_setvalue', 'qpv_setvalue'], step=1e-4, tag='sext'),
    ],
    targets=[
        xt.TargetSet(qx=qx, qy=qy, tol=1e-6, tag='tune'),
        xt.TargetSet(dqx=xi_x*qx, dqy=xi_y*qy, tol=1e-2, tag='chrom'),
    ])

# Optics of the matched machine, saved with the results
tw = line.twiss(method='6d')
bpms = np.array([n.startswith(('bph.', 'bpv.')) for n in tw.name])
optics_matched = {'qx': float(tw.qx), 'qy': float(tw.qy), 'dqx': float(tw.dqx), 'dqy': float(tw.dqy),
                  'c_minus': float(tw.c_minus),
                  'orbit_rms_x_mm': float(np.sqrt(np.mean(tw.x[bpms]**2)) * 1e3),
                  'orbit_rms_y_mm': float(np.sqrt(np.mean(tw.y[bpms]**2)) * 1e3)}
print(f"Case {case}, sweep {sweep_name}: {knob} {q_start:.4f} -> {q_end:.4f} over {num_turns} turns")
print("Matched optics:", optics_matched)

# Installing TIDP (m)
tidp_ap_tot = 147e-3
block_mvt = 29e-3
line.discard_tracker()
tidp = xc.EverestCollimator(length=4.3, material=xc.materials.CarbonFibreComposite,
                            jaw_L=tidp_ap_tot/2 + block_mvt, jaw_R=-tidp_ap_tot/2 + block_mvt)
line.xcoll.collimators.install(names=['tidp.11434'], elements=[tidp])
line.build_tracker()

# Particles
part = xp.generate_matched_gaussian_bunch(nemitt_x=nemitt_x, nemitt_y=nemitt_y, sigma_z=sigma_z,
                                          num_particles=num_particles, line=line)

# Tune sweep: the knob follows the time of the turn
t_rev = line.twiss4d().t_rev0
env[knob] = q_start + dq_per_turn * env.ref['t_turn_s'] / t_rev
line.enable_time_dependent_vars = True

# Track
line.xcoll.scattering.enable()
line.track(particles=part, num_turns=num_turns, time=True, with_progress=num_turns // 10)
line.xcoll.scattering.disable()
print(f"Done tracking in {line.time_last_track:.1f}s.")

# Save results (a loss in turn n: at_turn = n, knob = q_start + dq_per_turn * n; state <= 0: lost)
state = np.asarray(part.state)
keep = state != -999999
dico = {'case': case, 'sweep': sweep_name, 'knob': knob,
        'q_start': q_start, 'q_end': q_end, 'resonance': resonance, 'dq_per_turn': dq_per_turn,
        'num_turns': num_turns, 'qx': qx, 'qy': qy, 'xi_x': xi_x, 'xi_y': xi_y,
        'optics_matched': optics_matched,
        'at_turn': np.asarray(part.at_turn)[keep].tolist(),
        'state': state[keep].tolist(),
        'delta': np.asarray(part.delta)[keep].tolist()}

with open(f'death_turns_{case}_{sweep_name}.json', 'w') as fid:
    json.dump(dico, fid)
