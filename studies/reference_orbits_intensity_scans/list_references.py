"""List the reference shots of the off-momentum (RF sweep) scans, grouped by orbit.

Source: sps-offmom-scans/results (the reference plots of Analysis.ipynb):
  - REF_<correction>_{POS,NEG}: 10 Oct 2025 references per orbit correction
  - REFERENCE_{POS,NEG}/<time>_id<n>: references taken during the scans, grouped by date

One group = one orbit (same correction, same day); POS and NEG of a group share the orbit.
SVD correction: only REF_SVD_CORR_1.2_0.8 (1.2 um, 0.8e11, as the other corrections of 10 Oct)
is kept; the emittance/intensity variants are listed in SKIPPED. REFERENCE POS shots with a
midpoint below 5e-3 (too sharp a loss, probably an interlock) are discarded, as in Analysis.ipynb.

Each shot is one cycle; `cycle_stamp` (UTC, from the BCT header) is the time to fetch the orbit at.
The time in the REFERENCE_* file names is not always UTC (2025-09-05 15-44-00 and 19-06-00 are
local time, 2 h after the cycle stamp).

Run with the xcoll env:  python list_references.py   ->  reference_shots.csv, reference_groups.json
"""
import csv
import json
import sys
from pathlib import Path

SCANS = Path("/Users/lisepauwels/phd/code/sps-offmom-scans")
sys.path.insert(0, str(SCANS))
from bct import get_data_from_file  # noqa: E402
from plot import dr_to_delta, midpoint  # noqa: E402

HERE = Path(__file__).parent
RES = SCANS / "results"

# group name -> (description, source directory prefix, date filter for REFERENCE_*)
GROUPS = {
    "20251010_no_corr":      ("No orbit correction", "REF_NO_CORR", None),
    "20251010_zero_corr":    ("All correctors at zero", "REF_ZERO_CORR", None),
    "20251010_micado_corr":  ("MICADO correction", "REF_MICADO_CORR", None),
    "20251010_svd_corr":     ("SVD correction (1.2 um, 0.8e11)", "REF_SVD_CORR_1.2_0.8", None),
    "20250905_reference":    ("Scan references, 5 Sep 2025 (radial steering)", "REFERENCE", "2025-09-05"),
    "20250929_reference":    ("Scan references, 29 Sep 2025", "REFERENCE", "2025-09-29"),
    "20251010_reference":    ("Scan references, 10 Oct 2025 (1.6e11)", "REFERENCE", "2025-10-10"),
    "20251017_reference":    ("Scan references, 17 Oct 2025", "REFERENCE", "2025-10-17"),
}
SKIPPED = {
    "REF_SVD_CORR_1.2_1.6": "SVD correction, 1.2 um and 1.6e11 (other intensity)",
    "REF_SVD_CORR_2.1_0.8": "SVD correction, 2.1 um (other emittance)",
    "REF_SVD_CORR_2.2_1.5": "SVD correction, 2.22 um and 1.5e11 (other emittance and intensity)",
}


def shot(f, group):
    d = json.load(open(f))
    _, _, R, IR = get_data_from_file(f)
    mid = float(midpoint(1000 * dr_to_delta(R), IR))
    plane = f.parent.name.rsplit("_", 1)[1]
    return {
        "group": group, "plane": plane, "file": f"{f.parent.name}/{f.name}",
        "cycle_stamp": d["header"]["cycleStamp"], "acq_stamp": d["header"]["acqStamp"],
        "intensity_e10": round(d["data"]["intensityInjected"], 2),
        "midpoint_e-3": round(mid, 3),
        # last cell of Analysis.ipynb drops POS references with a midpoint below 5e-3: too sharp a
        # loss, probably an interlock, discarded (5 Sep POS, 10 Oct 12:11 POS)
        "in_reference_plot": not (f.parent.name.startswith("REFERENCE") and plane == "POS" and mid < 5),
        "studyname": d["studyname"],
    }


shots, groups, discarded = [], {}, []
for g, (desc, prefix, date) in GROUPS.items():
    files = []
    for plane in ("NEG", "POS"):
        pattern = f"{date}_*.json" if date else "*.json"
        files += sorted((RES / f"{prefix}_{plane}").glob(pattern))
    rows = [shot(f, g) for f in files]
    discarded += [r["file"] for r in rows if not r["in_reference_plot"]]
    rows = [r for r in rows if r["in_reference_plot"]]
    shots += rows
    groups[g] = {"description": desc, "source": prefix, "n_shots": len(rows),
                 "cycle_stamps": {p: [r["cycle_stamp"] for r in rows if r["plane"] == p] for p in ("NEG", "POS")}}

with open(HERE / "reference_shots.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(shots[0]))
    w.writeheader()
    w.writerows(shots)
with open(HERE / "reference_groups.json", "w") as fh:
    json.dump({"groups": groups, "skipped": SKIPPED, "discarded_shots": discarded}, fh, indent=2)

for g, v in groups.items():
    print(f"{g:24s} NEG {len(v['cycle_stamps']['NEG']):2d}  POS {len(v['cycle_stamps']['POS']):2d}  {v['description']}")
