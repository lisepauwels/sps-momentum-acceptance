import sys
import time

import numpy as np
import xobjects as xo
import xtrack as xt
import xpart as xp
import xcoll as xc

from machine import build_line, set_qx_offset, f_rf, qx, qy, xi_x, xi_y


# Arguments: <coupling> <config> <seed> <num_particles> <qx_rms> [threads] [max_turns],  e.g.  c0.02_qr1 sr41 0 50 0.003
# coupling: quad roll set (qr1, c0.02_qr1, c0.03_qr1: data/lines/20250616_<coupling>.json); config: sextupole roll set of
# data/sext_rolls.json, or 'none'; seed of the bunch: job number; qx_rms: rms of the Qx offset of the job (Gaussian,
# one offset per job: the particles do not interact, so a spread over the jobs is a spread over the particles)
coupling = str(sys.argv[1])
config = str(sys.argv[2])
seed = int(sys.argv[3])
num_particles = int(sys.argv[4])
qx_rms = float(sys.argv[5])

# Threads: 1 on HTCondor (one core, prebuilt kernels); more for a local run (OpenMP). max_turns: only for a short test
num_threads = int(sys.argv[6]) if len(sys.argv) > 6 else 1
max_turns = int(sys.argv[7]) if len(sys.argv) > 7 else None

# Qx offset of this job: its own generator, independent of the bunch (np.random.seed(seed) below); the same draws for
# every qx_rms, scaled
qx_offset = float(np.random.default_rng(100000 + seed).normal(0, 1)) * qx_rms

# Bunch (as in slow_sweep)
nemitt_x = 2e-6
nemitt_y = 2e-6
sigma_z = 0.224

# RF sweep to negative delta: the full sweep of the MD of 16 June 2025 (-32 mm radial steering = 3370 Hz), at its speed
# (1515 -> 3999 ms)
sweep = 3370
hz_per_turn = 0.03125

# Monitor: at this sextupole (largest roll of sr41)
monitor_at = 'lsd.30105'

# Saved: every turn the sums over the alive particles (centroid); every block of `block` turns the mean action of every
# particle; every turn all coordinates of the first `num_tbt` particles
block = 100
num_tbt = 5


# ---------------------------------------------------------------- Machine
line, skewness = build_line(coupling, config)
env = line.env
tw = line.twiss(method='6d')


def summary(tw, label):
    print(f"{label}: qx {tw.qx:.5f} qy {tw.qy:.5f} dqx {tw.dqx:.2f} dqy {tw.dqy:.2f} |C-| {tw.c_minus:.5f} "
          f"qs {tw.qs:.5f} rms orbit x {np.std(tw.x) * 1e3:.3f} mm y {np.std(tw.y) * 1e3:.3f} mm", flush=True)


summary(tw, 'central')

# Central machine (no offset): orbit and W matrix at the monitor against delta, to normalise x, px, y, py (here and
# afterwards), and the sweep. The same in every job, so combine.py can keep the first job's. Qx of a particle =
# opt_qx(delta) + qx_offset of its job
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
opt_delta, opt_co, opt_W = np.array(opt_delta), np.array(opt_co), np.array(opt_W)

# Only the optics connected to delta = 0 (as studies/emittance_exchange/results/common.py: load)
i0 = np.argmin(abs(opt_delta))
gaps = np.flatnonzero(np.diff(opt_delta) > 3e-4)
first = max([i + 1 for i in gaps if i < i0], default=0)
last = min([i + 1 for i in gaps if i >= i0], default=len(opt_delta))
norm_delta, norm_co, norm_Winv = opt_delta[first:last], opt_co[first:last], np.linalg.inv(opt_W[first:last])

# This job's Qx: knob, no rematch
set_qx_offset(line, qx_offset)
tw_job = line.twiss(method='6d')
summary(tw_job, f'job (qx_offset {qx_offset:+.5f})')


# ---------------------------------------------------------------- RF sweep: one speed, until the end
delta_per_hz = -1 / (f_rf * tw.beta0**2 * tw.slip_factor)
num_turns = int(np.ceil(sweep / hz_per_turn))
if max_turns is not None:
    num_turns = min(num_turns, max_turns)
num_turns = int(np.ceil(num_turns / block)) * block
delta_sweep = tw.delta[0] + delta_per_hz * hz_per_turn * np.arange(num_turns)
print(f"{num_turns} turns, {num_turns // block} blocks of {block}")


# ---------------------------------------------------------------- Install monitor and TIDP
line.discard_tracker()
# One block of turns at a time: the window of the monitor is moved after every block
monitor = xt.ParticlesMonitor(start_at_turn=0, stop_at_turn=block, num_particles=num_particles)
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
xc.RFSweep(line).prepare(sweep_per_turn=hz_per_turn)

num_blocks = num_turns // block
coords = ['x', 'px', 'y', 'py', 'zeta', 'delta']
# per turn, over the alive particles: count, sums of the coordinates and of the normalised coordinates (sqrt(um))
n_alive = np.zeros(num_turns, dtype=np.int32)
sums = {c: np.zeros(num_turns, dtype=np.float32) for c in coords + ['X', 'PX', 'Y', 'PY']}
# per particle and block: mean Jx, Jy [um] and delta over the alive turns of the block, alive turns in the block
J_block = np.zeros((2, num_particles, num_blocks), dtype=np.float32)
delta_block = np.zeros((num_particles, num_blocks), dtype=np.float32)
alive_block = np.zeros((num_particles, num_blocks), dtype=np.int16)
# all turns of the first num_tbt particles
tbt = {c: np.zeros((num_tbt, num_turns), dtype=np.float32) for c in coords}
tbt_alive = np.zeros((num_tbt, num_turns), dtype=bool)

line.xcoll.scattering.enable()
t_start = time.time()
for b in range(num_blocks):
    t0 = b * block
    monitor.start_at_turn, monitor.stop_at_turn = t0, t0 + block
    for c in coords + ['state']:
        getattr(monitor, c)[:] = 0
    line.track(particles=part, num_turns=block)

    alive = monitor.state > 0                                   # (particle, turn of the block)
    d = {c: getattr(monitor, c) for c in coords}
    # normalised (x, px, y, py): orbit at the particle's delta subtracted, W^-1 of the nearest delta, sqrt(um)
    dl = np.where(alive, d['delta'], 0.)
    z = np.array([d[c] - np.interp(dl, norm_delta, norm_co[:, i]) for i, c in enumerate(['x', 'px', 'y', 'py'])])
    nearest = abs(norm_delta[:, None, None] - dl[None]).argmin(axis=0)
    N = np.einsum('ptab,bpt->apt', norm_Winv[nearest], z) * np.sqrt(beta_gamma) * 1e3
    N[:, ~alive] = 0.
    for c in coords:
        sums[c][t0:t0 + block] = np.where(alive, d[c], 0.).sum(axis=0)
    for i, c in enumerate(['X', 'PX', 'Y', 'PY']):
        sums[c][t0:t0 + block] = N[i].sum(axis=0)
    n_alive[t0:t0 + block] = alive.sum(axis=0)

    na = alive.sum(axis=1)
    with np.errstate(invalid='ignore', divide='ignore'):
        J_block[0, :, b] = np.where(na > 0, ((N[0]**2 + N[1]**2) / 2).sum(axis=1) / na, 0.)
        J_block[1, :, b] = np.where(na > 0, ((N[2]**2 + N[3]**2) / 2).sum(axis=1) / na, 0.)
        delta_block[:, b] = np.where(na > 0, dl.sum(axis=1) / na, 0.)
    alive_block[:, b] = na

    for c in coords:
        tbt[c][:, t0:t0 + block] = np.where(alive[:num_tbt], d[c][:num_tbt], 0.)
    tbt_alive[:, t0:t0 + block] = alive[:num_tbt]

    if b % (num_blocks // 20 or 1) == 0:
        print(f"block {b}/{num_blocks}: {n_alive[t0 + block - 1]} alive, {time.time() - t_start:.0f} s", flush=True)
    if not part.state.max() > 0:
        # nothing left to track: stop; the arrays keep their full length (0 after this block), so the jobs still add up
        print(f"All particles lost in block {b} (turn {t0}-{t0 + block}): stopped", flush=True)
        break
line.xcoll.scattering.disable()
print(f"Done tracking in {time.time() - t_start:.0f} s.")


# ---------------------------------------------------------------- Save
order = np.argsort(part.particle_id)            # same particle order as the monitor rows
names = np.array(line.element_names)
np.savez_compressed(
    f'rf_sweep_{coupling}_{config}_qxrms{qx_rms:g}_seed{seed}.npz',
    # per turn: sums over the alive particles, and their number
    n_alive=n_alive, **{f'sum_{c}': v for c, v in sums.items()},
    # per particle and block of `block` turns
    Jx=J_block[0], Jy=J_block[1], delta_block=delta_block, alive_block=alive_block, block=block,
    # turn by turn, first num_tbt particles (0 once lost)
    **{f'tbt_{c}': v for c, v in tbt.items()}, tbt_alive=tbt_alive,
    # Loss per particle: turn, element, s, x and y where it was lost, and its state (> 0 = survived the sweep)
    at_turn=part.at_turn[order], at_element=names[part.at_element[order]], s=part.s[order],
    x_lost=part.x[order], y_lost=part.y[order], state=part.state[order],
    coupling=coupling, cminus=tw.c_minus, config=config, skewness=skewness, delta_sweep=delta_sweep,
    sweep_hz_per_turn=hz_per_turn, qx=qx, qy=qy,
    # this job's Qx offset and its machine (twiss after the knob); opt_* and delta_sweep are of the central machine
    qx_rms=qx_rms, qx_offset=qx_offset, qx_job=tw_job.qx, qy_job=tw_job.qy, dqx_job=tw_job.dqx, dqy_job=tw_job.dqy,
    cminus_job=tw_job.c_minus, qs_job=tw_job.qs, last_turn=t0 + block, xi_x=xi_x, xi_y=xi_y, seed=seed, num_particles=num_particles,
    beta_gamma=beta_gamma, monitor_at=monitor_at,
    opt_delta=opt_delta, opt_qx=opt_qx, opt_qy=opt_qy, opt_co=opt_co, opt_W=opt_W)
