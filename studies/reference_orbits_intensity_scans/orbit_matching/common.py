"""
Shared settings of the orbit matching of the 2025 reference groups. The model (line, magnets, orbit
matcher, configurations, coupling) is the one of sps-xsuite-model/orbit-model (model.py, imported).

Per group (= one measured mean orbit of ../orbit_retrieval/output/group_mean_orbits.csv):
    label   name in the plots
    qx, qy, xix, xiy   tunes and normalised chromaticity matched with the orbit. The 2025 scans were
            taken at the nominal working point of the momentum-acceptance MDs (20.13 / 20.18, xi = 0.5
            in both planes: the tune and chroma scans of sps-offmom-scans/Analysis_scans.ipynb are
            around it); not measured per group. Change here if a group was at another setting.
"""
import sys
from pathlib import Path

import pandas as pd

ORBIT_MODEL = Path("/Users/lisepauwels/phd/code/sps-xsuite-model/orbit-model")
sys.path.insert(0, str(ORBIT_MODEL))
import model as M  # noqa: E402,F401

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "output"
PLOTS = OUTPUT / "plots"
RETRIEVAL = HERE.parent / "orbit_retrieval" / "output" / "group_mean_orbits.csv"
TARGETS = OUTPUT / "measured_orbits.csv"  # copy of the group means, in the format of model.load_target

NOMINAL = dict(qx=20.13, qy=20.18, xix=0.5, xiy=0.5)
GROUPS = {
    "20251010_no_corr": dict(label="No corr.", **NOMINAL),
    "20251010_zero_corr": dict(label="Zero corr.", **NOMINAL),
    "20251010_micado_corr": dict(label="MICADO", **NOMINAL),
    "20251010_svd_corr": dict(label="SVD", **NOMINAL),
    "20250905_reference": dict(label="5 Sep ref.", **NOMINAL),
    "20250929_reference": dict(label="29 Sep ref.", **NOMINAL),
    "20251010_reference": dict(label="10 Oct ref.", **NOMINAL),
    "20251017_reference": dict(label="17 Oct ref.", **NOMINAL),
}

# shift configuration: quads only (random quad shifts seed 1, 100 um rms, then fitted), as q1 of orbit-model
QUAD_SEED, RMS_QUAD_UM = 1, 100.0
SHIFT_CONFIG = f"q{QUAD_SEED}"
# quad rolls: the medium set (qr2) fitted on 19 Aug 2026 for q1 (148 urad rms), applied unchanged
ROLL_SOURCE = ORBIT_MODEL / "output" / "rolls" / "quad_rolls.json"
QUAD_ROLL = "qr2"

# 2026 orbit-model dates, shown next to the 2025 groups for comparison (their q1__none / q1__qr2)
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
