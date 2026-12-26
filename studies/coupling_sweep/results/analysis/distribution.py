"""The initial bunch of cminus_c0.02: different in every job (turn-0 x of the 5 turn-by-turn particles of the first jobs),
sigma_z and sigma_delta at turn 0, and how many different turns the particles are lost on."""
import numpy as np

from common import COMBINED, load

d = load('cminus_c0.02')
t = np.load(COMBINED / 'cminus_c0.02_tbt.npz')
x0, z0, dl0 = t['tbt_x'][:, 0], t['tbt_zeta'][:, 0], t['tbt_delta'][:, 0]
print('seeds of the first jobs (file order)', t['seeds'][:4])
print('turn-0 x of the first 5 particles, first 4 jobs [mm]:')
print(np.round(x0[:20].reshape(4, 5) * 1e3, 3))
print(f'different turn-0 x over {len(x0)} turn-by-turn particles: {len(np.unique(x0))} | sigma_z {z0.std():.4f} m | '
      f'sigma_delta {dl0.std():.3e}')
at = d['at_turn'][d['state'] <= 0]
print(f'lost {len(at)} of {int(d["num_particles"])}, on {len(np.unique(at))} different turns')
