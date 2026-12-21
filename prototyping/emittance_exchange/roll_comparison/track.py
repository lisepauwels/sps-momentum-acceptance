"""
Tracking for the 3 strongest and 3 weakest sextupole roll sets (ranking of ../sext_rolls.json), x1 and x100, and without
sextupole rolls. Turn-by-turn x, px, y, py at the start of the line. No sweep. Settings: SETTINGS.md

    python track.py simple 20.13 [n_processes]      # bare machine
    python track.py real 20.13 [n_processes]        # May 2026 machine

Two particles: 0 starts at 3 sigma in x and y = 0; 1 starts at 3 sigma in x and in y.
Output: data/<machine>_Qx<Qx>.npz, arrays (case, particle, turn)
"""
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from formula_test.track import load   # same machines as in formula_test

NUM_TURNS = 6000


def track(job):
    name, scale = job
    for n, t in ROLLS[name].items():
        line.element_dict[n].rot_s_rad = scale * t
    p = line.build_particles(x_norm=[3.0, 3.0], y_norm=[0.0, 3.0], nemitt_x=2e-6, nemitt_y=2e-6, method="4d")
    line.track(p, num_turns=NUM_TURNS, turn_by_turn_monitor=True)
    assert np.all(p.state > 0), f"{job}: particle lost"
    m = line.record_last_track
    return [getattr(m, k).copy() for k in ("x", "px", "y", "py")]


if __name__ == "__main__":
    kind, qx = sys.argv[1], float(sys.argv[2])
    n_proc = int(sys.argv[3]) if len(sys.argv) > 3 else 4

    line = load(kind, qx)
    tw = line.twiss4d()
    sets = json.loads((HERE.parent / "sext_rolls.json").read_text())
    chosen = sets["ranking"][:3] + sets["ranking"][-3:]
    ROLLS = {k: sets[k]["rolls"] for k in chosen}
    ROLLS["none"] = dict.fromkeys(ROLLS[chosen[0]], 0.0)
    jobs = [("none", 0)] + [(k, s) for s in (1, 100) for k in chosen]

    line.build_tracker()
    with mp.get_context("fork").Pool(n_proc) as pool:
        res = np.array(pool.map(track, jobs, chunksize=1))

    out = HERE / "data" / f"{kind}_Qx{qx:.2f}.npz"
    out.parent.mkdir(exist_ok=True)
    np.savez_compressed(out, sets=[k for k, _ in jobs], scales=[s for _, s in jobs],
                        x=res[:, 0], px=res[:, 1], y=res[:, 2], py=res[:, 3],
                        qx=tw.qx, qy=tw.qy, betx=tw.betx[0], alfx=tw.alfx[0], bety=tw.bety[0], alfy=tw.alfy[0],
                        c_minus=tw.c_minus)
    print(f"saved {out.name}: qx {tw.qx:.4f} qy {tw.qy:.4f} |C-| {tw.c_minus:.5f}, {jobs}")
