"""
Step 2: configurations per group, in the format of orbit-model (self-contained, model.apply_config):
    q1__none   fitted quad shifts, no roll
    q1__qr2    same + the medium quad-roll set of orbit-model (q1/qr2, fitted on 19 Aug 2026 to the
               measured |C-|, 148 urad rms), applied unchanged (rolls belong to the magnet)
Knobs, delta and shifts are those of step 1: nothing is re-matched after the rolls.

    python step2_build_configs.py [--groups ...]

Output: output/<group>/configs.json
"""
import argparse

import common as C
from common import M


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--groups", nargs="+")
    args = a.parse_args()
    qr = M.read_json(C.ROLL_SOURCE)[C.SHIFT_CONFIG][C.QUAD_ROLL]
    for g in args.groups or C.available_groups():
        path = C.OUTPUT / g / "shift_configs.json"
        if not path.exists():
            print(f"{g}: run step 1 first")
            continue
        sc = M.read_json(path)[C.SHIFT_CONFIG]
        out = {}
        for k in (None, C.QUAD_ROLL):
            out[f"{C.SHIFT_CONFIG}__{k or 'none'}"] = dict(
                date=g, shift_config=C.SHIFT_CONFIG, quad_seed=sc["quad_seed"], sext_seed=None,
                quad_roll=k, quad_roll_seed=qr["roll_seed"] if k else None,
                quad_roll_source=f"orbit-model 20260819 {C.SHIFT_CONFIG}/{C.QUAD_ROLL}" if k else None,
                sext_roll=None, sext_roll_seed=None,
                optics=sc["optics"], delta=sc["delta"], knobs=sc["knobs"], shifts=sc["shifts"],
                rolls=qr["rolls"] if k else {})
        M.write_json(C.OUTPUT / g / "configs.json", out)
        print(f"{g}: {list(out)}")


if __name__ == "__main__":
    main()
