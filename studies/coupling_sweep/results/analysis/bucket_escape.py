"""Particles that leave the bucket (|zeta| > half an RF wavelength): the survivors at the end of the sweep (own delta in the
last block of 100 turns) and, among the turn-by-turn particles, which leave it, at which delta of the sweep, and how long
they live. The drift of the bucket centre, from the turn-by-turn particle that lives longest in the bucket."""
import numpy as np

from common import CASES, COMBINED, load

HALF_BUCKET = 299792458 / 200e6 / 2
for case in CASES:
    d = load(case)
    t = np.load(COMBINED / f'{case}_tbt.npz')
    ds = d['delta_sweep']
    surv = np.flatnonzero(d['state'] > 0)
    print(f"== {case}: {len(surv)} survivors of {int(d['num_particles'])}, own delta in the last block "
          f"{np.round(d['delta_block'][surv, -1] * 1e3, 2)} e-3, delta_sweep at the end {ds[-1] * 1e3:.2f}e-3")
    z, dl, al = t['tbt_zeta'], t['tbt_delta'], t['tbt_alive'] > 0
    out = (np.abs(z) > HALF_BUCKET) & al
    esc = out.any(axis=1)
    life = al.sum(axis=1)
    print(f"   turn-by-turn particles ({len(z)}): {esc.sum()} leave the bucket, at delta_sweep "
          f"{np.round(ds[out.argmax(axis=1)[esc]] * 1e3, 2)} e-3, alive until turn {life[esc]}")
    n = int(np.argmax(np.where(esc, -1, life)))
    for a in [0, 40000, 80000]:
        if a + 1000 <= life[n]:
            s = slice(a, a + 1000)
            print(f"   particle {n} (longest in the bucket), turns {a}-{a + 1000}: zeta {z[n, s].min():+.4f}..{z[n, s].max():+.4f} m, "
                  f"delta - delta_sweep {(dl[n, s] - ds[s]).min():+.2e}..{(dl[n, s] - ds[s]).max():+.2e}")
