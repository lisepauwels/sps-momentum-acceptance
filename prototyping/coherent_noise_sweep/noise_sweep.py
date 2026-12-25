"""
RF sweep of studies/emittance_exchange (same machine, sweep with its slow part, monitor, TIDP), no space charge,
with white dipole noise in x and y every turn: does the coherent (centroid) signal grow along the sweep as the
BBQ does (horizontal line x8 from delta = 0 to -4e-3)?

    python noise_sweep.py --config sr41 --num-particles 1000 --noise 2e-3 --threads 12

Noise: two xt.Exciter (one knl[0], one ksl[0]) at the monitor, independent gaussian kicks every turn, rms
--noise x the angular beam size sqrt(eps/beta) at the monitor. The whole bunch gets the same kick in one turn
(two samples per turn with the same value: an exciter sample index depends on zeta).
All particles in one job (the centroid is their mean). Tracking stops when fewer than 5 % are alive.

Output: outputs/noise<noise>_<config>_n<N>_seed<seed>.npz: centroid of all alive particles every turn
(cx, cpx, cy, cpy), n_alive, the first --save-particles particles turn by turn (format of the study), loss of all.
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import xcoll as xc
import xobjects as xo
import xpart as xp
import xtrack as xt

HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1] / 'studies' / 'emittance_exchange'
sys.path.insert(0, str(STUDY / 'scripts'))
from machine import build_line, f_rf, qx, qy, xi_x, xi_y  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--config', default='sr41')
ap.add_argument('--num-particles', type=int, default=1000)
ap.add_argument('--noise', type=float, default=2e-3, help='rms kick per turn, in angular beam sizes at the monitor')
ap.add_argument('--save-particles', type=int, default=200, help='particles saved turn by turn')
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--threads', type=int, default=12)
args = ap.parse_args()

# Bunch, sweep and monitor: as in studies/emittance_exchange/scripts/script.py
nemitt_x = 2e-6
nemitt_y = 2e-6
sigma_z = 0.224
sweep = 3000
hz_per_turn = 0.5
slow_factor = 4
slow_start = -1.0e-3
slow_end = -2.5e-3
monitor_at = 'lsd.30105'

os.chdir(STUDY)
line, skewness = build_line(args.config)
os.chdir(HERE)
env = line.env
tw = line.twiss(method='6d')
print(f"{args.config}: qx {tw.qx:.5f} qy {tw.qy:.5f} dqx {tw.dqx:.2f} dqy {tw.dqy:.2f} |C-| {tw.c_minus:.5f}")

opt_delta, opt_qx, opt_qy, opt_co, opt_W = [], [], [], [], []
for delta in np.arange(-7.0e-3, 2.6e-3, 2.5e-4):
    try:
        tw4d = line.twiss4d(delta0=delta)
    except Exception:
        continue
    i = list(tw4d.name).index(monitor_at)
    opt_delta.append(delta)
    opt_qx.append(tw4d.qx)
    opt_qy.append(tw4d.qy)
    opt_co.append([tw4d.x[i], tw4d.px[i], tw4d.y[i], tw4d.py[i]])
    opt_W.append(tw4d.W_matrix[i][:4, :4])

delta_per_hz = -1 / (f_rf * tw.beta0**2 * tw.slip_factor)
hz = np.array([0, (slow_start - tw.delta[0]) / delta_per_hz, (slow_end - tw.delta[0]) / delta_per_hz, sweep])
speed = np.array([hz_per_turn, hz_per_turn / slow_factor, hz_per_turn])
turns = np.concatenate([[0], np.cumsum(np.diff(hz) / speed)])
num_turns = int(turns[-1])
delta_sweep = tw.delta[0] + delta_per_hz * np.interp(np.arange(num_turns), turns, hz)

np.random.seed(args.seed)
part = xp.generate_matched_gaussian_bunch(nemitt_x=nemitt_x, nemitt_y=nemitt_y, sigma_z=sigma_z,
                                          num_particles=args.num_particles, line=line)
beta_gamma = part.beta0[0] * part.gamma0[0]

# ---------------------------------------------------------------- Noise, monitor, TIDP
i_mon = list(tw.name).index(monitor_at)
theta_x = args.noise * np.sqrt(nemitt_x / beta_gamma / tw.betx[i_mon])
theta_y = args.noise * np.sqrt(nemitt_y / beta_gamma / tw.bety[i_mon])
rng = np.random.default_rng(1000 + args.seed)
noise = {p: rng.standard_normal(num_turns + 2) for p in 'xy'}
frev = 1 / tw.T_rev0
for p, theta in zip('xy', [theta_x, theta_y]):
    samples = noise[p][(np.arange(2 * num_turns + 2) + 1) // 2]        # index 2n-1 and 2n: turn n
    kw = dict(knl=[theta]) if p == 'x' else dict(ksl=[theta])
    line.insert(f'noise_{p}', obj=xt.Exciter(samples=samples, sampling_frequency=2 * frev, frev=frev, **kw),
                at=f'{monitor_at}@start')
monitor = xt.ParticlesMonitor(start_at_turn=0, stop_at_turn=num_turns, num_particles=args.num_particles)
line.insert('monitor_sext', obj=monitor, at=f'{monitor_at}@start')
tidp_ap_tot = 147e-3
block_mvt = 29e-3
tidp = xc.EverestCollimator(length=4.3, material=xc.materials.CarbonFibreComposite,
                            jaw_L=tidp_ap_tot/2 + block_mvt, jaw_R=-tidp_ap_tot/2 + block_mvt)
line.xcoll.collimators.install(names=['tidp.11434'], elements=[tidp])
line.build_tracker(_context=xo.ContextCpu(omp_num_threads=args.threads))

xc.RFSweep(line).prepare(sweep_per_turn=hz_per_turn)
env.functions['sweep_hz'] = xt.FunctionPieceWiseLinear(x=turns * tw.t_rev0, y=hz)
env['rf_sweep_df'] = f'sweep_hz(t_turn_s + {tw.t_rev0})'

# ---------------------------------------------------------------- Track
print(f"noise {args.noise} (theta_x {theta_x:.2e}, theta_y {theta_y:.2e} rad), {args.num_particles} particles, "
      f"{num_turns} turns, {args.threads} threads")
t_start = time.time()
line.xcoll.scattering.enable()
block = 500
last_turn = num_turns
for t0 in range(0, num_turns, block):
    t1 = min(t0 + block, num_turns)
    line.track(particles=part, num_turns=t1 - t0)
    n_alive = (part.state > 0).sum()
    print(f"turn {t1}/{num_turns}: δ {delta_sweep[t1 - 1]:.2e}, alive {n_alive}/{args.num_particles}, "
          f"{(time.time() - t_start) / 60:.1f} min", flush=True)
    if n_alive < 0.05 * args.num_particles:
        last_turn = t1
        break
line.xcoll.scattering.disable()
t_track = time.time() - t_start
print(f"Tracking: {t_track / 60:.1f} min ({t_track / last_turn * 1e3:.1f} ms/turn)")

# ---------------------------------------------------------------- Save
monitor = line['monitor_sext']
order = np.argsort(part.particle_id)
names = np.array(line.element_names)
alive_m = monitor.state > 0
n_alive_m = alive_m.sum(axis=0)
centroid = {c: np.where(alive_m, getattr(monitor, c[1:]), 0).sum(axis=0) / np.maximum(n_alive_m, 1)
            for c in ['cx', 'cpx', 'cy', 'cpy']}
k = slice(0, args.save_particles)
(HERE / 'outputs').mkdir(exist_ok=True)
out = HERE / 'outputs' / f'noise{args.noise:g}_{args.config}_n{args.num_particles}_seed{args.seed}.npz'
np.savez_compressed(
    out,
    x=monitor.x[k].astype(np.float32), px=monitor.px[k].astype(np.float32),
    y=monitor.y[k].astype(np.float32), py=monitor.py[k].astype(np.float32),
    delta=monitor.delta[k].astype(np.float32), alive=alive_m[k],
    at_turn=part.at_turn[order], at_element=names[part.at_element[order]], s=part.s[order], state=part.state[order],
    n_alive_all=n_alive_m, last_turn=last_turn,
    config=args.config, skewness=skewness, delta_sweep=delta_sweep, sweep_hz_per_turn=hz_per_turn,
    slow_start=slow_start, slow_end=slow_end, slow_factor=slow_factor,
    qx=qx, qy=qy, xi_x=xi_x, xi_y=xi_y, seed=args.seed, beta_gamma=beta_gamma, monitor_at=monitor_at,
    opt_delta=opt_delta, opt_qx=opt_qx, opt_qy=opt_qy, opt_co=opt_co, opt_W=opt_W,
    noise=args.noise, theta_x=theta_x, theta_y=theta_y, noise_x=noise['x'][:num_turns], noise_y=noise['y'][:num_turns],
    kick_turns=np.array([], dtype=int), t_track=t_track, **centroid)
print(f"Saved {out}")
