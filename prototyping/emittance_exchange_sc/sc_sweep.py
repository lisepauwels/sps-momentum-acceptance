"""
The RF sweep of studies/emittance_exchange (same machine, sweep, monitor, TIDP), with frozen space-charge lenses.
Local prototype for a later HTCondor study. Why this model and how the feedback works: README.md.

    python sc_sweep.py --sc scheduled --schedule schedules/run0_sr41.npz      # lenses follow the sweep (run 1)
    python sc_sweep.py --sc frozen                                             # lenses fixed at δ = 0, for comparison
    python sc_sweep.py --sc none                                               # no space charge

Space charge (--sc):
    none       no lenses
    frozen     xfields SpaceChargeBiGaussian lenses, --intensity p (8.35e10), set once at δ = 0 with the nominal emittances
    scheduled  the same lenses, updated every --update turns from a schedule (make_schedule.py):
                 centre   closed orbit at the δ of the sweep (twiss4d without lenses, on a δ grid)
                 size     sigma = sqrt(beta(δ) eps(turn) + (D(δ) delta_rms(turn))^2), eps and delta_rms of the schedule
                 charge   intensity x surviving fraction of the schedule
    quasi      the scheduled lenses, but the centre follows the centroid of the tracked particles at every lens and every
               turn (xfields quasi-frozen, mean only), so the lens does not act on the centroid: coherent tune unshifted,
               as in the machine. Size from the schedule; charge = weight of the alive particles (weight = intensity / N).
               All particles must be in one job (the centre is their mean).
                 python sc_sweep.py --sc quasi --schedule schedules/run0_sr41.npz --num-particles 1000 --kick 0.1 --kick-every 500 --threads 12
--kick: coherent offset in x and y, in betatron sigma, every --kick-every turns (0: only at turn 0), so the centroid
has a signal, as for the BBQ. The centroid of the alive particles is saved every turn (cx, cpx, cy, cpy).
The bunch is matched without space charge, then the lenses are installed (as in prototyping/integer_stopband),
before the TIDP: the installation cannot slice a collimator.

Output: outputs/sc_<sc>[_<schedule>]_I<intensity>_<config>_n<num_particles>_seed<seed>.npz, the format of the study (monitor every
turn, loss of every particle), so make_schedule.py and the study post-processing read it.
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import xcoll as xc
import xfields as xf
import xobjects as xo
import xpart as xp
import xtrack as xt

HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1] / 'studies' / 'emittance_exchange'
sys.path.insert(0, str(STUDY / 'scripts'))
from machine import build_line, f_rf, qx, qy, xi_x, xi_y  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--config', default='sr41', help='sextupole roll set (sr41: highest skewness)')
ap.add_argument('--sc', choices=['none', 'frozen', 'scheduled', 'quasi'], default='scheduled')
ap.add_argument('--schedule', type=Path, help='schedules/<name>.npz (make_schedule.py), for --sc scheduled')
ap.add_argument('--update', type=int, default=100, help='turns between two updates of the lenses')
ap.add_argument('--num-particles', type=int, default=50)
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--threads', type=int, default=1)
ap.add_argument('--intensity', type=float, default=8.35e10, help='MD 16 June 2025 afternoon, SPS.USER.MD2, BCTDC.51456 after injection')
ap.add_argument('--interactions', type=int, default=540, help='number of lenses around the ring')
ap.add_argument('--kick', type=float, default=0., help='coherent offset in x and y, in betatron sigma')
ap.add_argument('--kick-every', type=int, default=0, help='turns between two kicks, multiple of --update (0: only at turn 0)')
args = ap.parse_args()
if args.sc in ('scheduled', 'quasi') and args.schedule is None:
    ap.error('--sc scheduled/quasi needs --schedule')
if args.kick_every % args.update:
    ap.error('--kick-every must be a multiple of --update')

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


# ---------------------------------------------------------------- Machine (machine.py reads data/ of the study)
schedule_file = args.schedule.resolve() if args.schedule else None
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

# ---------------------------------------------------------------- Bunch, matched without space charge
np.random.seed(args.seed)
part = xp.generate_matched_gaussian_bunch(nemitt_x=nemitt_x, nemitt_y=nemitt_y, sigma_z=sigma_z,
                                          num_particles=args.num_particles, line=line,
                                          total_intensity_particles=args.intensity if args.sc == 'quasi' else None)
beta_gamma = part.beta0[0] * part.gamma0[0]

# ---------------------------------------------------------------- Space-charge lenses
sc_names = []
if args.sc != 'none':
    lprofile = xf.LongitudinalProfileQGaussian(number_of_particles=args.intensity, sigma_z=sigma_z, z0=0., q_parameter=1.)
    xf.install_spacecharge_frozen(line=line, longitudinal_profile=lprofile, nemitt_x=nemitt_x, nemitt_y=nemitt_y,
                                  sigma_z=sigma_z, num_spacecharge_interactions=args.interactions)
    sc_names = [nn for nn, ee in zip(line.element_names, line.elements) if isinstance(ee, xf.SpaceChargeBiGaussian)]

if args.sc in ('scheduled', 'quasi'):
    schedule = dict(np.load(schedule_file))
    if len(schedule['turn']) < num_turns:
        sys.exit(f"Schedule has {len(schedule['turn'])} turns, the sweep {num_turns}")
    # Optics at the lenses on a δ grid over the sweep, without the lenses
    line_off = line.copy(_context=xo.ContextCpu()).filter_elements(exclude_types_starting_with='SpaceCh')
    line_off.build_tracker()
    grid, at_lenses = [], []
    for delta in np.arange(delta_sweep.max() + 2.5e-4, delta_sweep.min() - 2.5e-4, -2.5e-4):
        try:
            t = line_off.twiss4d(delta0=delta).rows[sc_names]
        except Exception:
            print(f"No optics at δ = {delta:.2e}: the lenses keep the last δ with optics")
            continue
        grid.append(delta)
        at_lenses.append([t.x, t.y, t.betx, t.bety, t.dx, t.dy])
    grid = np.array(grid)[::-1]                          # increasing, for np.interp
    at_lenses = np.array(at_lenses)[::-1]                # (delta, quantity, lens)
    print(f"Lens optics at {len(grid)} δ from {grid[0]:.2e} to {grid[-1]:.2e}")


def update_lenses(t0, t1, delta=None):
    """Lenses for turns t0 .. t1 - 1: optics at the δ of the sweep in the middle (or at delta), schedule averaged over the turns"""
    if delta is None:
        delta = delta_sweep[(t0 + t1) // 2]
    k = np.clip(np.searchsorted(grid, delta) - 1, 0, len(grid) - 2)
    w = np.clip((delta - grid[k]) / (grid[k + 1] - grid[k]), 0, 1)
    x, y, betx, bety, dx, dy = (1 - w) * at_lenses[k] + w * at_lenses[k + 1]
    ex = schedule['nemitt_x'][t0:t1].mean() / beta_gamma
    ey = schedule['nemitt_y'][t0:t1].mean() / beta_gamma
    drms = schedule['delta_rms'][t0:t1].mean()
    intensity = args.intensity * schedule['alive_fraction'][t0:t1].mean()
    sigma_x = np.sqrt(betx * ex + (dx * drms)**2)
    sigma_y = np.sqrt(bety * ey + (dy * drms)**2)
    for i, nn in enumerate(sc_names):
        lens = line[nn]
        lens.sigma_x, lens.sigma_y = sigma_x[i], sigma_y[i]
        if args.sc == 'scheduled':                      # quasi: centre and charge from the particles at every lens
            lens.mean_x, lens.mean_y = x[i], y[i]
            lens.longitudinal_profile.number_of_particles = intensity
    return dict(turn=t0, delta=delta, sigma_x=sigma_x.mean(), sigma_y=sigma_y.mean(), intensity=intensity)


# ---------------------------------------------------------------- Optics with the lenses, for the normalisation
# Same δ grid and monitor as opt_*; at every δ the lenses as they are when the sweep is at that δ (schedule of
# that turn; turn 0 for δ above the start). Zero amplitude: the tunes are those of the core of the bunch.
opt_sc = {k: [] for k in ['delta', 'qx', 'qy', 'co', 'W']}
if args.sc in ('frozen', 'scheduled'):
    line.build_tracker()
    for delta in opt_delta:
        if args.sc == 'scheduled':
            t = int(np.argmin(abs(delta_sweep - delta))) if delta < delta_sweep[0] else 0
            update_lenses(t, min(t + args.update, num_turns), delta=delta)
        try:
            tw4d = line.twiss4d(delta0=delta)
        except Exception:
            continue
        i = list(tw4d.name).index(monitor_at)
        for k, v in zip(opt_sc, [delta, tw4d.qx, tw4d.qy, [tw4d.x[i], tw4d.px[i], tw4d.y[i], tw4d.py[i]],
                                 tw4d.W_matrix[i][:4, :4]]):
            opt_sc[k].append(v)
    print(f"With the lenses at δ = 0: qx {np.interp(0, opt_sc['delta'], opt_sc['qx']):.4f} "
          f"qy {np.interp(0, opt_sc['delta'], opt_sc['qy']):.4f} (without: {np.interp(0, opt_delta, opt_qx):.4f} "
          f"{np.interp(0, opt_delta, opt_qy):.4f})")

# ---------------------------------------------------------------- Monitor and TIDP (after the lenses)
line.discard_tracker()
if args.sc == 'quasi':
    xf.replace_spacecharge_with_quasi_frozen(line, update_mean_x_on_track=True, update_mean_y_on_track=True,
                                             update_sigma_x_on_track=False, update_sigma_y_on_track=False)
    line.discard_tracker()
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

# ---------------------------------------------------------------- Track, in blocks of --update turns
print(f"{args.sc}, {args.num_particles} particles, {num_turns} turns, {len(sc_names)} lenses, {args.threads} threads")
t_start = time.time()
history = []
sig_x0 = np.sqrt(tw.betx[0] * nemitt_x / beta_gamma)
sig_y0 = np.sqrt(tw.bety[0] * nemitt_y / beta_gamma)
kick_turns = []
line.xcoll.scattering.enable()
for t0 in range(0, num_turns, args.update):
    t1 = min(t0 + args.update, num_turns)
    if args.sc in ('scheduled', 'quasi'):
        history.append(update_lenses(t0, t1))
    if args.kick and (t0 == 0 or (args.kick_every and t0 % args.kick_every == 0)):
        alive = part.state > 0
        part.x[alive] += args.kick * sig_x0
        part.y[alive] += args.kick * sig_y0
        kick_turns.append(t0)
    line.track(particles=part, num_turns=t1 - t0)
    if t0 // args.update % 10 == 0:
        print(f"turn {t1}/{num_turns}: δ {delta_sweep[t1 - 1]:.2e}, alive {(part.state > 0).sum()}/{args.num_particles}, "
              f"{(time.time() - t_start) / 60:.1f} min", flush=True)
line.xcoll.scattering.disable()
t_track = time.time() - t_start
print(f"Tracking: {t_track / 60:.1f} min ({t_track / num_turns * 1e3:.1f} ms/turn)")

# ---------------------------------------------------------------- Save
monitor = line['monitor_sext']
order = np.argsort(part.particle_id)
names = np.array(line.element_names)
tag = args.sc + (f'_{schedule_file.stem}' if args.sc in ('scheduled', 'quasi') else '')
if args.kick:
    tag += f'_kick{args.kick:g}every{args.kick_every}'
alive_m = monitor.state > 0
n_alive_m = np.maximum(alive_m.sum(axis=0), 1)
centroid = {c: np.where(alive_m, getattr(monitor, c[1:]), 0).sum(axis=0) / n_alive_m for c in ['cx', 'cpx', 'cy', 'cpy']}
(HERE / 'outputs').mkdir(exist_ok=True)
out = HERE / 'outputs' / f'sc_{tag}_I{args.intensity:.3g}_{args.config}_n{args.num_particles}_seed{args.seed}.npz'
np.savez_compressed(
    out,
    x=monitor.x.astype(np.float32), px=monitor.px.astype(np.float32),
    y=monitor.y.astype(np.float32), py=monitor.py.astype(np.float32),
    delta=monitor.delta.astype(np.float32), alive=monitor.state > 0,
    at_turn=part.at_turn[order], at_element=names[part.at_element[order]], s=part.s[order], state=part.state[order],
    config=args.config, skewness=skewness, delta_sweep=delta_sweep, sweep_hz_per_turn=hz_per_turn,
    slow_start=slow_start, slow_end=slow_end, slow_factor=slow_factor,
    qx=qx, qy=qy, xi_x=xi_x, xi_y=xi_y, seed=args.seed, beta_gamma=beta_gamma, monitor_at=monitor_at,
    opt_delta=opt_delta, opt_qx=opt_qx, opt_qy=opt_qy, opt_co=opt_co, opt_W=opt_W,
    opt_delta_sc=opt_sc['delta'], opt_qx_sc=opt_sc['qx'], opt_qy_sc=opt_sc['qy'], opt_co_sc=opt_sc['co'], opt_W_sc=opt_sc['W'],
    sc=args.sc, schedule=str(schedule_file), update=args.update, intensity=args.intensity,
    interactions=args.interactions, t_track=t_track,
    lens_turn=[h['turn'] for h in history], lens_delta=[h['delta'] for h in history],
    lens_sigma_x=[h['sigma_x'] for h in history], lens_sigma_y=[h['sigma_y'] for h in history],
    lens_intensity=[h['intensity'] for h in history],
    kick=args.kick, kick_turns=kick_turns, kick_sigma_x=sig_x0, kick_sigma_y=sig_y0, **centroid)
print(f"Saved {out}")
