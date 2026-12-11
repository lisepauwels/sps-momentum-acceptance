"""
Collect the matched closed orbits (quad shifts only, shift configuration `q1`) into orbits/<name>.json,
and copy the quad-roll file of sps-xsuite-model/orbit-model next to them.

Sources:
    sps-xsuite-model/orbit-model/output/<date>/shift_configs.json             2026 MDs (26 May, 19 Aug, 24 Aug)
    studies/reference_orbits_intensity_scans/orbit_matching/output/<group>/   2025 reference groups (10 Oct)

Each orbits/<name>.json:
    name, label, source, shift_config, optics {qx, qy, xix, xiy}, delta, knobs,
    shifts {quad: [shift_x, shift_y]} (m, TOTALS incl. the doglegs: set them, do not add),
    summary (fit residual, quad rms, tunes, c_minus as given by the matching),
    measured {H|V: {element, s_m, mean_mm, model_mm}} (BPM orbit used in the fit, mm)

Sextupole entries of the source are dropped: they are all zero in q1 (no sextupole shift).

Run once (any env with pandas): python make_orbit_files.py
"""
import json
import shutil
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ORBIT_MODEL = Path("/Users/lisepauwels/phd/code/sps-xsuite-model/orbit-model/output")
REF_2025 = REPO / "studies" / "reference_orbits_intensity_scans" / "orbit_matching" / "output"
JUN_2025 = REPO / "studies" / "20250616_orbit_scan" / "output" / "matching"
OUT = HERE / "orbits"
SHIFT_CONFIG = "q1"

SOURCES = {
    # name: (folder, label)
    "20260526": (ORBIT_MODEL / "20260526", "26 May 2026"),
    "20260819": (ORBIT_MODEL / "20260819", "19 Aug 2026"),
    "20260824": (ORBIT_MODEL / "20260824", "24 Aug 2026"),
    "20251010_no_corr": (REF_2025 / "20251010_no_corr", "10 Oct 2025, no corr."),
    "20251010_zero_corr": (REF_2025 / "20251010_zero_corr", "10 Oct 2025, zero corr."),
    "20251010_micado_corr": (REF_2025 / "20251010_micado_corr", "10 Oct 2025, MICADO"),
    "20251010_svd_corr": (REF_2025 / "20251010_svd_corr", "10 Oct 2025, SVD"),
    # not matched yet (orbit to fetch on SWAN): skipped until their shift_configs.json exists
    "20250905_reference": (REF_2025 / "20250905_reference", "5 Sep 2025, ref."),
    "20250929_reference": (REF_2025 / "20250929_reference", "29 Sep 2025, ref."),
    "20251010_reference": (REF_2025 / "20251010_reference", "10 Oct 2025, ref."),
    "20251017_reference": (REF_2025 / "20251017_reference", "17 Oct 2025, ref."),
    "20250616_chroma_scan": (JUN_2025 / "20250616_chroma_scan", "16 Jun 2025, chroma scan"),
}
QUAD_FAMILIES = ("qf", "qd", "qfa", "qda")


def build(name, folder, label):
    cfg = json.loads((folder / "shift_configs.json").read_text())[SHIFT_CONFIG]
    shifts = {k: v for k, v in cfg["shifts"].items() if k.split(".")[0] in QUAD_FAMILIES}
    dropped = {k: v for k, v in cfg["shifts"].items() if k not in shifts}
    assert all(x == 0 and y == 0 for x, y in dropped.values()), f"{name}: non-zero non-quad shifts"

    fit = pd.read_csv(folder / "orbit_fit.csv")
    fit = fit[fit.shift_config == SHIFT_CONFIG]
    measured = {p: {c: fit.loc[fit.plane == p, c].tolist() for c in ("element", "s_m", "mean_mm", "model_mm")}
                for p in "HV"}
    return dict(name=name, label=label, source=str(folder), shift_config=SHIFT_CONFIG,
                optics=cfg["optics"], delta=cfg["delta"], knobs=cfg["knobs"],
                shifts=shifts, summary=cfg["summary"], measured=measured)


def main():
    OUT.mkdir(exist_ok=True)
    missing = []
    for name, (folder, label) in SOURCES.items():
        if not (folder / "shift_configs.json").exists():
            missing.append(name)
            continue
        orbit = build(name, folder, label)
        (OUT / f"{name}.json").write_text(json.dumps(orbit, indent=1))
        s = orbit["summary"]
        print(f"{name:22s} {len(orbit['shifts'])} quads, delta={orbit['delta']:.2e}, "
              f"res x/y = {s['res_rms_x_mm']:.2f}/{s['res_rms_y_mm']:.2f} mm")
    shutil.copy(ORBIT_MODEL / "rolls" / "quad_rolls.json", HERE / "quad_rolls.json")
    print("copied quad_rolls.json")
    if missing:
        print(f"not matched yet, skipped: {', '.join(missing)}")


if __name__ == "__main__":
    main()
