"""
Random rolls (rot_s_rad) of the 108 chromatic sextupoles (lsf, lsd), unscaled.

Gaussian, each set normalised to exactly --rms. Default 100 urad: same order as the quad roll sets of
orbit-model2 (qr1/qr2/qr3: 53/184/263 urad rms); no measurement fixes the sextupole rolls.
The factor that makes them stronger is applied in the notebook, not here.

    python generate_sext_rolls.py [--n 50] [--rms 100]

Output: sext_rolls.json, same format as the quad rolls (step3b): {sr<seed>: {roll_seed, rms_urad, max_urad, rolls}}
"""
import argparse
import json
from pathlib import Path

import numpy as np
import xtrack as xt

HERE = Path(__file__).resolve().parent
LINE = "orbit-model2/lines/20260526_dpp_0/step3a_q1_qr3.json"


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--n", type=int, default=50, help="number of sets (seeds 1..n)")
    a.add_argument("--rms", type=float, default=100, help="roll rms [urad]")
    args = a.parse_args()

    line = xt.load(str(HERE.parents[2] / "sps-xsuite-model" / LINE))
    tte = line.env.elements.get_table()
    # Parent elements: sliced sextupoles take the roll of their parent
    sexts = [str(n) for n in tte.rows[tte.element_type == "Sextupole"].name if n.startswith(("lsf.", "lsd."))]

    out = dict(from_line=LINE, settings=vars(args))
    for seed in range(1, args.n + 1):
        theta = np.random.default_rng([seed, 3]).normal(size=len(sexts))
        theta *= args.rms * 1e-6 / np.sqrt(np.mean(theta**2))
        out[f"sr{seed}"] = dict(roll_seed=seed, rms_urad=args.rms, max_urad=float(abs(theta).max() * 1e6),
                                rolls={n: float(t) for n, t in zip(sexts, theta)})
    (HERE / "sext_rolls.json").write_text(json.dumps(out, indent=1))
    print(f"{args.n} sets, {len(sexts)} sextupoles, rms {args.rms:g} urad")


if __name__ == "__main__":
    main()
