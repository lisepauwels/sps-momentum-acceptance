"""
The RF sweep of studies/step_losses (same line builder, machine, MD-speed sweep, monitor, TIDP, output format) with
scheduled frozen space-charge lenses (prototyped in prototyping/step_losses_sc, model of prototyping/emittance_exchange_sc).
Run from the study folder (HTCondor: the job folder, with scripts/ and data/ unpacked).

    python scripts/script.py <coupling> <config> <seed> <num_particles> <schedule> [intensity] [threads] [max_turns]
    python scripts/script.py c0.02_qr1 sr41 0 50 run0_c0.02                  # one HTCondor job (one core)
    python scripts/script.py c0.02_qr1 sr41 0 50 none                        # the same without lenses

<schedule>: data/schedules/<schedule>.npz (make_schedule.py of prototyping/step_losses_sc), or none (no lenses).
[intensity]: 8.35e10 (MD 16 June 2025, SPS.USER.MD2). [threads]: 1 on HTCondor, more for a local OpenMP run.

Lenses: 540 xfields SpaceChargeBiGaussian, updated every block of 100 turns from the schedule:
    centre   closed orbit at the delta of the sweep (twiss4d without lenses, on a delta grid of 2.5e-4)
    size     sigma = sqrt(beta(delta) eps(turn) + (D(delta) delta_rms(turn))^2)
    charge   intensity x surviving fraction (turn)
The bunch (2 um, sigma_z 0.224 m, as step_losses) is matched without space charge, then the lenses are installed,
before the monitor and the TIDP. The normalisation (orbit and W against delta) is that of the machine without lenses:
the BBQ sees the coherent tune, which direct space charge does not shift. No Qx offset (qx_rms 0).

Output: rf_sweep_<coupling>_<config>_sc<schedule>_seed<seed>.npz, the format of studies/step_losses (5 particles turn
by turn), plus the settings, sc_tune_shift and the lens history.
"""
import sys
import time

import numpy as np
import xcoll as xc
import xfields as xf
import xobjects as xo
import xpart as xp
import xtrack as xt

from machine import build_line, f_rf, qx, qy, xi_x, xi_y

coupling = str(sys.argv[1])
config = str(sys.argv[2])
seed = int(sys.argv[3])
num_particles = int(sys.argv[4])
schedule_name = str(sys.argv[5])
intensity = float(sys.argv[6]) if len(sys.argv) > 6 else 8.35e10
num_threads = int(sys.argv[7]) if len(sys.argv) > 7 else 1
max_turns = int(sys.argv[8]) if len(sys.argv) > 8 else None
sc = 'none' if schedule_name == 'none' else 'scheduled'
interactions = 540

# Bunch (as step_losses and coupling_sweep)
nemitt = 2e-6
sigma_z = 0.224
qx_rms, qx_offset = 0., 0.

# Sweep and monitor: as studies/step_losses/scripts/script.py
sweep = 3370
hz_per_turn = 0.03125
monitor_at = 'lsd.30105'
block = 100                     # also the update interval of the lenses
num_tbt = 5


# ---------------------------------------------------------------- Machine
line, skewness = build_line(coupling, config)
env = line.env
tw = line.twiss(method='6d')


def summary(tw, label):
    print(f"{label}: qx {tw.qx:.5f} qy {tw.qy:.5f} dqx {tw.dqx:.2f} dqy {tw.dqy:.2f} |C-| {tw.c_minus:.5f} "
          f"qs {tw.qs:.5f} rms orbit x {np.std(tw.x) * 1e3:.3f} mm y {np.std(tw.y) * 1e3:.3f} mm", flush=True)


summary(tw, 'central')

# Central machine without lenses: orbit and W at the monitor against delta (normalisation), and the sweep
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
opt_delta, opt_co, opt_W = np.array(opt_delta), np.array(opt_co), np.array(opt_W)
i0 = np.argmin(abs(opt_delta))
gaps = np.flatnonzero(np.diff(opt_delta) > 3e-4)
first = max([i + 1 for i in gaps if i < i0], default=0)
last = min([i + 1 for i in gaps if i >= i0], default=len(opt_delta))
norm_delta, norm_co, norm_Winv = opt_delta[first:last], opt_co[first:last], np.linalg.inv(opt_W[first:last])

delta_per_hz = -1 / (f_rf * tw.beta0**2 * tw.slip_factor)
num_turns = int(np.ceil(sweep / hz_per_turn))
if max_turns is not None:
    num_turns = min(num_turns, max_turns)
num_turns = int(np.ceil(num_turns / block)) * block
delta_sweep = tw.delta[0] + delta_per_hz * hz_per_turn * np.arange(num_turns)

tw_job = tw

# ---------------------------------------------------------------- Bunch, matched without space charge
np.random.seed(seed)
part = xp.generate_matched_gaussian_bunch(nemitt_x=nemitt, nemitt_y=nemitt, sigma_z=sigma_z,
                                          num_particles=num_particles, line=line)
beta_gamma = part.beta0[0] * part.gamma0[0]

# ---------------------------------------------------------------- Space-charge lenses
sc_names = []
history = []
if sc == 'scheduled':
    schedule = dict(np.load(f'data/schedules/{schedule_name}.npz'))
    if len(schedule['turn']) < num_turns:
        sys.exit(f"Schedule has {len(schedule['turn'])} turns, the sweep {num_turns}")
    lprofile = xf.LongitudinalProfileQGaussian(number_of_particles=intensity, sigma_z=sigma_z, z0=0.,
                                               q_parameter=1.)
    xf.install_spacecharge_frozen(line=line, longitudinal_profile=lprofile, nemitt_x=nemitt,
                                  nemitt_y=nemitt, sigma_z=sigma_z,
                                  num_spacecharge_interactions=interactions)
    sc_names = [nn for nn, ee in zip(line.element_names, line.elements) if isinstance(ee, xf.SpaceChargeBiGaussian)]

    # Optics at the lenses on a delta grid over the sweep, without the lenses
    line_off = line.copy(_context=xo.ContextCpu()).filter_elements(exclude_types_starting_with='SpaceCh')
    line_off.build_tracker()
    grid, at_lenses = [], []
    for delta in np.arange(delta_sweep.max() + 2.5e-4, delta_sweep.min() - 2.5e-4, -2.5e-4):
        try:
            t = line_off.twiss4d(delta0=delta).rows[sc_names]
        except Exception:
            print(f"No optics at delta = {delta:.2e}: the lenses keep the last delta with optics")
            continue
        grid.append(delta)
        at_lenses.append([t.x, t.y, t.betx, t.bety, t.dx, t.dy])
    grid = np.array(grid)[::-1]                          # increasing, for np.interp
    at_lenses = np.array(at_lenses)[::-1]                # (delta, quantity, lens)
    print(f"{len(sc_names)} lenses; optics at {len(grid)} delta from {grid[0]:.2e} to {grid[-1]:.2e}", flush=True)


def update_lenses(t0, t1):
    """Lenses for turns t0 .. t1 - 1: optics at the delta of the sweep in the middle, schedule averaged over the turns"""
    delta = delta_sweep[(t0 + t1) // 2]
    k = np.clip(np.searchsorted(grid, delta) - 1, 0, len(grid) - 2)
    w = np.clip((delta - grid[k]) / (grid[k + 1] - grid[k]), 0, 1)
    x, y, betx, bety, dx, dy = (1 - w) * at_lenses[k] + w * at_lenses[k + 1]
    ex = schedule['nemitt_x'][t0:t1].mean() / beta_gamma
    ey = schedule['nemitt_y'][t0:t1].mean() / beta_gamma
    drms = schedule['delta_rms'][t0:t1].mean()
    charge = intensity * schedule['alive_fraction'][t0:t1].mean()
    sigma_x = np.sqrt(betx * ex + (dx * drms)**2)
    sigma_y = np.sqrt(bety * ey + (dy * drms)**2)
    for i, nn in enumerate(sc_names):
        lens = line[nn]
        lens.sigma_x, lens.sigma_y = sigma_x[i], sigma_y[i]
        lens.mean_x, lens.mean_y = x[i], y[i]
        lens.longitudinal_profile.number_of_particles = charge
    return dict(turn=t0, delta=delta, sigma_x=sigma_x.mean(), sigma_y=sigma_y.mean(), intensity=charge)


if sc == 'scheduled':
    # check that the lenses act: tunes of the core (zero amplitude) at the start, with the lenses of turn 0
    line.build_tracker()
    update_lenses(0, block)
    tw_sc = line.twiss4d()
    print(f"With the lenses at the start: qx {tw_sc.qx:.5f} qy {tw_sc.qy:.5f} (without: {tw_job.qx:.5f} "
          f"{tw_job.qy:.5f}): shift {tw_sc.qx - tw_job.qx:+.4f} {tw_sc.qy - tw_job.qy:+.4f}", flush=True)
    sc_tune_shift = [tw_sc.qx - tw_job.qx, tw_sc.qy - tw_job.qy]
else:
    sc_tune_shift = [0., 0.]

# ---------------------------------------------------------------- Monitor and TIDP (after the lenses)
line.discard_tracker()
monitor = xt.ParticlesMonitor(start_at_turn=0, stop_at_turn=block, num_particles=num_particles)
line.insert('monitor_sext', obj=monitor, at=f'{monitor_at}@start')
tidp_ap_tot = 147e-3
block_mvt = 29e-3
tidp = xc.EverestCollimator(length=4.3, material=xc.materials.CarbonFibreComposite,
                            jaw_L=tidp_ap_tot/2 + block_mvt, jaw_R=-tidp_ap_tot/2 + block_mvt)
line.xcoll.collimators.install(names=['tidp.11434'], elements=[tidp])
line.build_tracker(_context=xo.ContextCpu(omp_num_threads=num_threads) if num_threads > 1 else xo.ContextCpu())
xc.RFSweep(line).prepare(sweep_per_turn=hz_per_turn)

# ---------------------------------------------------------------- Track, in blocks of 100 turns (as step_losses)
num_blocks = num_turns // block
coords = ['x', 'px', 'y', 'py', 'zeta', 'delta']
n_alive = np.zeros(num_turns, dtype=np.int32)
sums = {c: np.zeros(num_turns, dtype=np.float32) for c in coords + ['X', 'PX', 'Y', 'PY']}
J_block = np.zeros((2, num_particles, num_blocks), dtype=np.float32)
delta_block = np.zeros((num_particles, num_blocks), dtype=np.float32)
alive_block = np.zeros((num_particles, num_blocks), dtype=np.int16)
tbt = {c: np.zeros((num_tbt, num_turns), dtype=np.float32) for c in coords}
tbt_alive = np.zeros((num_tbt, num_turns), dtype=bool)

print(f"{sc}, {num_particles} particles, {num_turns} turns, {len(sc_names)} lenses, {num_threads} threads",
      flush=True)
line.xcoll.scattering.enable()
t_start = time.time()
t0 = 0
for b in range(num_blocks):
    t0 = b * block
    if sc == 'scheduled':
        history.append(update_lenses(t0, t0 + block))
    monitor.start_at_turn, monitor.stop_at_turn = t0, t0 + block
    for c in coords + ['state']:
        getattr(monitor, c)[:] = 0
    line.track(particles=part, num_turns=block)

    alive = monitor.state > 0
    d = {c: getattr(monitor, c) for c in coords}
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
        print(f"block {b}/{num_blocks}: delta {delta_sweep[t0]:.2e}, {n_alive[t0 + block - 1]} alive, "
              f"{(time.time() - t_start) / 60:.1f} min", flush=True)
    if not part.state.max() > 0:
        print(f"All particles lost in block {b} (turn {t0}-{t0 + block}): stopped", flush=True)
        break
line.xcoll.scattering.disable()
t_track = time.time() - t_start
print(f"Tracking: {t_track / 60:.1f} min ({t_track / (t0 + block) * 1e3:.1f} ms/turn)", flush=True)

# ---------------------------------------------------------------- Save
order = np.argsort(part.particle_id)
names = np.array(line.element_names)
out = f'rf_sweep_{coupling}_{config}_sc{schedule_name}_seed{seed}.npz'
np.savez_compressed(
    out,
    n_alive=n_alive, **{f'sum_{c}': v for c, v in sums.items()},
    Jx=J_block[0], Jy=J_block[1], delta_block=delta_block, alive_block=alive_block, block=block,
    **{f'tbt_{c}': v for c, v in tbt.items()}, tbt_alive=tbt_alive,
    at_turn=part.at_turn[order], at_element=names[part.at_element[order]], s=part.s[order],
    x_lost=part.x[order], y_lost=part.y[order], state=part.state[order],
    coupling=coupling, cminus=tw.c_minus, config=config, skewness=skewness, delta_sweep=delta_sweep,
    sweep_hz_per_turn=hz_per_turn, qx=qx, qy=qy, xi_x=xi_x, xi_y=xi_y, seed=seed,
    num_particles=num_particles, beta_gamma=beta_gamma, monitor_at=monitor_at,
    qx_rms=qx_rms, qx_offset=qx_offset, qx_job=tw_job.qx, qy_job=tw_job.qy, dqx_job=tw_job.dqx,
    dqy_job=tw_job.dqy, cminus_job=tw_job.c_minus, qs_job=tw_job.qs, last_turn=t0 + block,
    opt_delta=opt_delta, opt_qx=opt_qx, opt_qy=opt_qy, opt_co=opt_co, opt_W=opt_W,
    # space charge
    sc=sc, schedule=schedule_name, intensity=intensity, interactions=interactions,
    nemitt=nemitt, sigma_z=sigma_z, sc_tune_shift=sc_tune_shift, t_track=t_track,
    lens_turn=[h['turn'] for h in history], lens_delta=[h['delta'] for h in history],
    lens_sigma_x=[h['sigma_x'] for h in history], lens_sigma_y=[h['sigma_y'] for h in history],
    lens_intensity=[h['intensity'] for h in history])
print(f"Saved {out}")
