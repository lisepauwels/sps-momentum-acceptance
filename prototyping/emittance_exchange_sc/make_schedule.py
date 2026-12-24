"""
Schedule of the space-charge lenses for sc_sweep.py, from a run of the sweep: per turn, the emittances, the momentum
spread and the surviving fraction of the bunch. See README.md (manual feedback).

    python make_schedule.py <run.npz> <name>
    python make_schedule.py ../../studies/emittance_exchange/results/combined/sr41.npz run0_sr41   # run 0: no SC

<run.npz>: a combined file of the study, or an output of sc_sweep.py (same format).
Output: schedules/<name>.npz with turn, delta_sweep, nemitt_x, nemitt_y [m], delta_rms, alive_fraction.
    nemitt: mean action of the particles alive at that turn (normalised coordinates at their own δ, so betatron only)
    delta_rms: rms of δ of the particles alive at that turn, around their mean
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'studies' / 'emittance_exchange' / 'results'))
from common import load, normalised  # noqa: E402

run, name = Path(sys.argv[1]), sys.argv[2]
d = load(run)
alive = d['alive']
n_particles, n_turns = alive.shape

J_sum = np.zeros((2, n_turns))
for n in range(n_particles):
    stop = int(alive[n].sum())                       # alive in turns 0 .. stop - 1
    if stop == 0:
        continue
    x, px, y, py = normalised(d, n, stop)
    J_sum[0, :stop] += (x**2 + px**2) / 2
    J_sum[1, :stop] += (y**2 + py**2) / 2
n_alive = alive.sum(axis=0)
with np.errstate(invalid='ignore', divide='ignore'):
    nemitt = J_sum / n_alive * 1e-6                  # um -> m
    delta = np.where(alive, d['delta'], np.nan)
    delta_rms = np.nanstd(delta, axis=0)

# After the last particle: keep the last values (the lenses are then without beam anyway: alive_fraction = 0)
last = max(int(np.flatnonzero(n_alive > 0)[-1]), 0)
nemitt[:, last + 1:] = nemitt[:, [last]]
delta_rms[last + 1:] = delta_rms[last]

(HERE / 'schedules').mkdir(exist_ok=True)
out = HERE / 'schedules' / f'{name}.npz'
np.savez(out, turn=np.arange(n_turns), delta_sweep=d['delta_sweep'][:n_turns], nemitt_x=nemitt[0], nemitt_y=nemitt[1],
         delta_rms=delta_rms, alive_fraction=n_alive / n_particles, source=str(run))
print(f"{out}: nemitt_x {nemitt[0, 0] * 1e6:.2f} -> {nemitt[0, last] * 1e6:.2f} um, nemitt_y {nemitt[1, 0] * 1e6:.2f} -> "
      f"{nemitt[1, last] * 1e6:.2f} um, delta_rms {delta_rms[0]:.2e}, alive at the end {n_alive[-1] / n_particles:.0%}")
