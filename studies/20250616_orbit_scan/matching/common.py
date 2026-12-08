"""
Settings of the orbit matching of 16 June 2025, read by the steps of
../../reference_orbits_intensity_scans/orbit_matching (run through the wrappers of this folder, which put
this file first on the path as `common`). Same method: model.py of sps-xsuite-model/orbit-model, quad
shifts only (q1), then the medium quad-roll set qr2 of 19 Aug 2026 applied unchanged.

Optics matched with the orbit: 20.13 / 20.18, xi = 0.5 / 0.5. The orbit is the mean over the chroma
scan (xi = 0.5, 0.7, 1.0): the closed orbit before the sweep does not depend on xi to first order.
"""
import sys
from pathlib import Path

import pandas as pd

ORBIT_MODEL = Path("/Users/lisepauwels/phd/code/sps-xsuite-model/orbit-model")
sys.path.insert(0, str(ORBIT_MODEL))
import model as M  # noqa: E402,F401

HERE = Path(__file__).resolve().parent
MATCHING = HERE.parents[1] / "reference_orbits_intensity_scans" / "orbit_matching"   # the step scripts
OUTPUT = HERE.parent / "output" / "matching"
PLOTS = OUTPUT / "plots"
RETRIEVAL = HERE.parent / "output" / "retrieval" / "group_mean_orbits.csv"
TARGETS = OUTPUT / "measured_orbits.csv"  # copy of the group mean, in the format of model.load_target

NOMINAL = dict(qx=20.13, qy=20.18, xix=0.5, xiy=0.5)
GROUPS = {"20250616_chroma_scan": dict(label="16 Jun 2025", **NOMINAL)}

QUAD_SEED, RMS_QUAD_UM = 1, 100.0
SHIFT_CONFIG = f"q{QUAD_SEED}"
ROLL_SOURCE = ORBIT_MODEL / "output" / "rolls" / "quad_rolls.json"
QUAD_ROLL = "qr2"

REF_2026 = {"20260526": "26 May 2026", "20260819": "19 Aug 2026", "20260824": "24 Aug 2026"}
CMINUS_MEASURED = ("20260819", 8.0e-3, 0.32e-3)


def optics(group):
    return {k: GROUPS[group][k] for k in ("qx", "qy", "xix", "xiy")}


def write_targets():
    """group_mean_orbits.csv -> measured_orbits.csv (column date = group). Returns the groups found."""
    df = pd.read_csv(RETRIEVAL)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    df.rename(columns={"group": "date"})[["date", "plane", "channel_name", "s_m", "mean_mm", "std_cycles_mm", "n_cycles"]] \
        .to_csv(TARGETS, index=False)
    return [g for g in GROUPS if g in set(df.group)]


def available_groups():
    if not TARGETS.exists():
        return []
    have = set(pd.read_csv(TARGETS, dtype={"date": str}).date)
    return [g for g in GROUPS if g in have]


def load_target(line, group):
    return M.load_target(line, group, path=TARGETS)


def run_step(name):
    """run ../../reference_orbits_intensity_scans/orbit_matching/<name> with this common"""
    import runpy
    sys.modules["common"] = sys.modules[__name__]
    runpy.run_path(str(MATCHING / name), run_name="__main__")
