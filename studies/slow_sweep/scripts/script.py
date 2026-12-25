import sys

import numpy as np
import xobjects as xo
import xtrack as xt
import xpart as xp
import xcoll as xc

from machine import build_line, f_rf, qx, qy, xi_x, xi_y


# Arguments: <config> <seed> <num_particles> <slow_hz_per_turn> [threads],  e.g.  sr41 0 50 0.03125
# config: sextupole roll set of data/sext_rolls.json, or 'none'; seed of the bunch: job number;
# slow_hz_per_turn: speed of the sweep from slow_start to the end
config = str(sys.argv[1])
seed = int(sys.argv[2])
num_particles = int(sys.argv[3])
slow_hz_per_turn = float(sys.argv[4])

# Threads: 1 on HTCondor (one core, prebuilt kernels); more for a local run (OpenMP)
num_threads = int(sys.argv[5]) if len(sys.argv) > 5 else 1

# Bunch
nemitt_x = 2e-6
nemitt_y = 2e-6
sigma_z = 0.224

# RF sweep to negative delta: always the full 3000 Hz. 0.5 Hz/turn until delta = slow_start, then slow_hz_per_turn until the end
sweep = 3000
hz_per_turn = 0.5
slow_start = -1.0e-3

# Monitor: at this sextupole (largest roll of sr41)
monitor_at = 'lsd.30105'


# ---------------------------------------------------------------- Machine
line, skewness = build_line(config)
env = line.env
tw = line.twiss(method='6d')
print(f"qx {tw.qx:.5f} qy {tw.qy:.5f} dqx {tw.dqx:.2f} dqy {tw.dqy:.2f} |C-| {tw.c_minus:.5f}")

# Orbit and W matrix at the monitor against delta: needed afterwards to normalise x, px, y, py
opt_delta, opt_qx, opt_qy, opt_co, opt_W = [], [], [], [], []
for delta in np.arange(-7.0e-3, 2.6e-3, 2.5e-4):
    try:
        tw4d = line.twiss4d(delta0=delta)
    except Exception:
        print(f"No stable optics at delta = {delta:.2e}")
        continue
    i = list(tw4d.name).index(monitor_at)
    opt_delta.append(delta)
    opt_qx.append(tw4d.qx)
    opt_qy.append(tw4d.qy)
    opt_co.append([tw4d.x[i], tw4d.px[i], tw4d.y[i], tw4d.py[i]])
    opt_W.append(tw4d.W_matrix[i][:4, :4])


# ---------------------------------------------------------------- RF sweep: fast, then slow until the end
delta_per_hz = -1 / (f_rf * tw.beta0**2 * tw.slip_factor)
hz = np.array([0, (slow_start - tw.delta[0]) / delta_per_hz, sweep])
speed = np.array([hz_per_turn, slow_hz_per_turn])
turns = np.concatenate([[0], np.cumsum(np.diff(hz) / speed)])     # turn at which each value of hz is reached
num_turns = int(np.ceil(turns[-1]))
delta_sweep = tw.delta[0] + delta_per_hz * np.interp(np.arange(num_turns), turns, hz)
print(f"Slow ({slow_hz_per_turn} Hz/turn) from turn {turns[1]:.0f}, {num_turns} turns in total")


# ---------------------------------------------------------------- Install monitor and TIDP
line.discard_tracker()
monitor = xt.ParticlesMonitor(start_at_turn=0, stop_at_turn=num_turns, num_particles=num_particles)
line.insert('monitor_sext', obj=monitor, at=f'{monitor_at}@start')

tidp_ap_tot = 147e-3
block_mvt = 29e-3
tidp = xc.EverestCollimator(length=4.3, material=xc.materials.CarbonFibreComposite,
                            jaw_L=tidp_ap_tot/2 + block_mvt, jaw_R=-tidp_ap_tot/2 + block_mvt)
line.xcoll.collimators.install(names=['tidp.11434'], elements=[tidp])
line.build_tracker(_context=xo.ContextCpu(omp_num_threads=num_threads) if num_threads > 1 else xo.ContextCpu())


# ---------------------------------------------------------------- Track
np.random.seed(seed)
part = xp.generate_matched_gaussian_bunch(nemitt_x=nemitt_x, nemitt_y=nemitt_y, sigma_z=sigma_z,
                                          num_particles=num_particles, line=line)
beta_gamma = part.beta0[0] * part.gamma0[0]

# RFSweep only knows one speed: prepare it, then replace its frequency shift by the fast-slow one
xc.RFSweep(line).prepare(sweep_per_turn=hz_per_turn)
env.functions['sweep_hz'] = xt.FunctionPieceWiseLinear(x=turns * tw.t_rev0, y=hz)
env['rf_sweep_df'] = f'sweep_hz(t_turn_s + {tw.t_rev0})'

line.xcoll.scattering.enable()
line.track(particles=part, num_turns=num_turns, time=True, with_progress=num_turns // 20)
line.xcoll.scattering.disable()
print(f"Done tracking in {line.time_last_track:.1f}s.")


# ---------------------------------------------------------------- Save: (particle, turn) arrays, 0 once lost
monitor = line['monitor_sext']
order = np.argsort(part.particle_id)            # same particle order as the monitor rows
names = np.array(line.element_names)
np.savez_compressed(
    f'rf_sweep_{config}_slow{slow_hz_per_turn}_seed{seed}.npz',
    x=monitor.x.astype(np.float32), px=monitor.px.astype(np.float32),
    y=monitor.y.astype(np.float32), py=monitor.py.astype(np.float32),
    zeta=monitor.zeta.astype(np.float32), delta=monitor.delta.astype(np.float32), alive=monitor.state > 0,
    # Loss per particle: turn, element, s, x and y where it was lost, and its state (> 0 = survived the sweep)
    at_turn=part.at_turn[order], at_element=names[part.at_element[order]], s=part.s[order],
    x_lost=part.x[order], y_lost=part.y[order], state=part.state[order],
    config=config, skewness=skewness, delta_sweep=delta_sweep, sweep_hz_per_turn=hz_per_turn,
    slow_hz_per_turn=slow_hz_per_turn, slow_start=slow_start,
    qx=qx, qy=qy, xi_x=xi_x, xi_y=xi_y, seed=seed, beta_gamma=beta_gamma, monitor_at=monitor_at,
    opt_delta=opt_delta, opt_qx=opt_qx, opt_qy=opt_qy, opt_co=opt_co, opt_W=opt_W)
