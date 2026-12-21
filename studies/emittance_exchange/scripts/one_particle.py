"""
One particle per config, local: which lines (resonances) are in its spectrum?

    python scripts/one_particle.py 20.133        Qx (from the study folder; all configs, 8 at the same time)
    python scripts/one_particle.py 20.108        Qx closer to 2Qx - Qy (Qy stays 20.204)
    python scripts/one_particle.py 20.108 x100   strongest and weakest set with rolls x100, as in prototyping/roll_comparison

Starts at 3 sigma in x and in y, 6000 turns, no sweep, RF off, delta = 0.
Output: results/one_particle/data/Qx<Qx>/<config>.npz (or Qx<Qx>_x100)
"""
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

from machine import build_line

CONFIGS = ['none'] + json.load(open('data/sext_rolls.json'))['ranking']


def track(config, qx, x100=False):
    if x100:
        # matched without sextupole rolls, then the rolls x100 (not matched again)
        line, _ = build_line('none', qx=qx)
        roll_set = json.load(open('data/sext_rolls.json'))[config]
        skewness = roll_set['h2001_over_median']
        for name, roll in roll_set['rolls'].items():
            line.element_dict[name].rot_s_rad = 100 * roll
    else:
        line, skewness = build_line(config, qx=qx)
    line['actcse.31632'].voltage = 0
    tw = line.twiss4d()
    particle = line.build_particles(x_norm=3, y_norm=3, nemitt_x=2e-6, nemitt_y=2e-6, method='4d')
    line.track(particle, num_turns=6000, turn_by_turn_monitor=True)
    m = line.record_last_track
    out = Path(f'results/one_particle/data/Qx{qx:g}' + '_x100' * x100)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / f'{config}.npz', skewness=skewness, lost=particle.state[0] <= 0,
             x=m.x[0], px=m.px[0], y=m.y[0], py=m.py[0], qx=tw.qx, qy=tw.qy,
             betx=tw.betx[0], alfx=tw.alfx[0], bety=tw.bety[0], alfy=tw.alfy[0])
    print(f'{config}: qx {tw.qx:.4f} qy {tw.qy:.4f}, lost: {particle.state[0] <= 0}', flush=True)


if __name__ == '__main__':
    qx = float(sys.argv[1])
    x100 = 'x100' in sys.argv
    configs = [arg for arg in sys.argv[2:] if arg != 'x100']       # only these: ... one_particle.py 20.108 none sr41
    if not configs:
        configs = ['sr41', 'sr17'] if x100 else CONFIGS
    with mp.Pool(8) as pool:
        pool.starmap(track, [(config, qx, x100) for config in configs], chunksize=1)
