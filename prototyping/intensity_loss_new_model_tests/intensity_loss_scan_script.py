import numpy as np
from pathlib import Path
import sys
import json

import xobjects as xo
import xtrack as xt
import xpart as xp
import xobjects as xo
import xcoll as xc

def remove_offmom_bpms_apers(line, exn=3.5e-6, nrj=21, pmass=0.938, bucket_height=3e-3, n_buckets=2):
    "Remove apertures of off-momentum BPMs which give flanges as bottlenecks"
    tt = line.get_table()
    tw = line.twiss()
    mask_disp = 5*np.sqrt(tw.betx*exn*pmass/nrj)+n_buckets*bucket_height*tw.dx > 0.025
    mask_bpm = ['bp' in name for name in tt.name]
    mask_aper = np.array(['aper' in name for name in tt.name])
    offmom_bpms = tt.name[mask_disp & mask_bpm & ~mask_aper]
    aper_to_remove = [f'{name}{suffix}' for name in offmom_bpms for suffix in ('.a_aper', '.b_aper')]
    line.remove(aper_to_remove)


plane = str(sys.argv[1])
if plane not in ['DPpos', 'DPneg']:
    raise ValueError("Plane must be either 'DPpos' or 'DPneg'.")
xi_x = float(sys.argv[2])
xi_y = float(sys.argv[3])
num_particles = int(sys.argv[4]) if len(sys.argv) > 4 else 2000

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
qx = 20.13 + 0.05
qy = 20.18 + 0.05

# Setting line variables
line = xt.load('../../data/sps_with_aperture_inj_q20_beam_sagitta4.json')
env = line.env
cavity_elements, cavity_names = line.get_elements_of_type(xt.Cavity)
for name in cavity_names:
    line[name].frequency = 200e6
    line[name].lag = 180
    line[name].voltage = 0
# line['acl.31735'].voltage = 0 #setting 800 cav to 0V
line['actcse.31632'].voltage = 3.0e6

tw = line.twiss()
remove_offmom_bpms_apers(line, exn=3.5e-6, nrj=21, pmass=0.938, bucket_height=3e-3, n_buckets=2)

# Installing errors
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

# Set the strengths according to Hannes' measurements
# for nn in mba:
#     env[nn].knl = np.array([b1*0., b2*0., b3*2.12e-3, b4*0., b5*-5.74, b6*0.])

# for nn in mbb:
#     env[nn].knl = np.array([b1*0., b2*0., b3*-3.19e-3, b4*0., b5*-5.10, b6*0.])

# for nn in qf:
#     env[nn].knl = np.array([b1*0., b2*0., b3*0., b4*0.75e-1, b5*0., b6*-0.87e3])

# for nn in qd:
#     env[nn].knl = np.array([b1*0., b2*0., b3*0., b4*-2.03e-1, b5*0., b6*2.04e3])

# New model 
for nn in mba:
    env[nn].knl = np.array([b1*0., b2*0., b3*8.92863062376558e-06,   b4*0.,       b5*-1.6271899631371554,  b6*0.])
for nn in mbb:
    env[nn].knl = np.array([b1*0., b2*0., b3*-2.606543641240525e-05,  b4*0.,       b5*-1.1800693058580867,  b6*0.])
for nn in qf:
    env[nn].knl = np.array([b1*0., b2*0., b3*0.,        b4*0.025520870077609926,  b5*0.,     b6*-114.8869977018476])
for nn in qd:
    env[nn].knl = np.array([b1*0., b2*0., b3*0.,        b4*-0.029783873625363777, b5*0.,     b6*-749.9978975055122])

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


#Context and parameters
context = xo.ContextCpu()

sweep = 6000
sweep = -abs(sweep) if plane == 'DPpos' else abs(sweep)
num_turns = 6000
nemitt_x = 2e-6
nemitt_y = 2e-6
sigma_z = 0.224
sweep_per_turn = sweep/num_turns

#Installing TIDP
tidp_ap_tot = 147e-3  # m (147 mm)
block_mvt = 29e-3     # m (29 mm)

line.discard_tracker()
tidp = xc.EverestCollimator(length=4.3, material=xc.materials.Carbon, jaw_L= tidp_ap_tot/2 + block_mvt, jaw_R = -tidp_ap_tot/2 + block_mvt)
# line.xcoll.collimators.install(names=['tidp.11434'], elements=[tidp])
line.xcoll.collimators.install(names='tidp.11434', elements=tidp)

line.build_tracker()

#particles
part = xp.generate_matched_gaussian_bunch(nemitt_x=nemitt_x,
                                          nemitt_y=nemitt_y,
                                          sigma_z=sigma_z, num_particles=num_particles, line=line)

line.discard_tracker()
line.build_tracker(_context=xo.ContextCpu(omp_num_threads='auto'))
rf_sweep = xc.RFSweep(line)
sweep_per_turn = -abs(sweep_per_turn) if plane == 'DPpos' else abs(sweep_per_turn)
rf_sweep.prepare(sweep_per_turn=sweep_per_turn)
rf_sweep.info()

# Track during RF sweep:
line.xcoll.scattering.enable()
line.track(particles=part, num_turns=num_turns, time=True, with_progress=5)
line.xcoll.scattering.disable()
print(f"Done sweeping RF in {line.time_last_track:.1f}s.")
line.discard_tracker()
line.build_tracker(_context=xo.ContextCpu())

# Save results
output_dir = Path(__file__).resolve().parent / "results"
output_dir.mkdir(exist_ok=True)

stem = f'xi_{xi_x}_{xi_y}_tune_{qx}_{qy}_{plane}'
dico = {'sweep_per_turn': sweep_per_turn,
        'at_turn' : part.at_turn.copy().tolist()}

with open(output_dir / f'death_turns_{stem}.json', 'w') as fid:
    json.dump(dico, fid, indent=4)

ThisLM = xc.LossMap(line, line_is_reversed=False, part=part)
# ThisLM.plot(savefig=str(output_dir / f'loss_map_{stem}.pdf'))
ThisLM.to_json(str(output_dir / f'LM_{stem}.json'))