"""
Fetch the ALPS closed orbit (+ BCT) of the reference shots (../reference_shots.csv) with the BPM
framework, stored with the other MDs:

    data/bpms/data/<md_date>/<group>/timestamp_table.csv
    data/bpms/data/<md_date>/<group>/<NEG|POS>/{bct,bpms_H,bpms_V}_<local ts>.parquet

group = reference group without its date (20251010_no_corr -> 20251010/no_corr), name = RF-sweep
side. MD configs: bpm_framework/config/md_2025*.py. Resumable (rows already fetched are skipped).

Run it yourself, in a shell with NXCALS credentials (not delegated to an agent):

    cd /Users/lisepauwels/phd/code/sps-momentum-acceptance/studies/reference_orbits_intensity_scans/orbit_retrieval
    export PYSPARKX_RBAC_USER=lpauwels
    read -s "PYSPARKX_RBAC_PASSWORD?RBAC password: "; echo; export PYSPARKX_RBAC_PASSWORD     # zsh
    python fetch_orbits.py --group 20251010_no_corr     # one group first, to test
    python fetch_orbits.py                              # all groups
    python fetch_orbits.py --table-only                 # only write the tables, no NXCALS

If a crate's channelNames differ from crate_bpm_map.json (2026 map), the fetch stops with
"rerun build_bpm_map.py for this MD": the 2025 map is different, see the README.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
BPM_FRAMEWORK = Path("/Users/lisepauwels/phd/data/bpms/bpm_framework")
sys.path.insert(0, str(BPM_FRAMEWORK))
sys.path.insert(0, str(BPM_FRAMEWORK / "scripts"))

from bpm_core import io_data  # noqa: E402
from config.md_2025_offmom import CYCLE_LENGTH_S, SELECTOR  # noqa: E402

SHOTS = HERE.parent / "reference_shots.csv"


def split_group(group: str) -> tuple[str, str]:
    """20251010_no_corr -> ("20251010", "no_corr")"""
    md_date, sub = group.split("_", 1)
    return md_date, sub


def table_path(group: str) -> Path:
    md_date, sub = split_group(group)
    return io_data.DATA_ROOT / md_date / sub / "timestamp_table.csv"


def build_table(group: str, shots: pd.DataFrame) -> Path:
    """Write the group's timestamp table; keeps the beam_present/crates_saved flags of rows already
    fetched, so re-running does not redo them."""
    path = table_path(group)
    rows = []
    for _, r in shots[shots.group == group].iterrows():
        ts = pd.Timestamp(r.cycle_stamp)
        rows.append({"name": r.plane, "timestamp": str(ts), "local_time": io_data.local_timestamp_from_utc(ts),
                     "selector": SELECTOR, "cycle_length_s": CYCLE_LENGTH_S,
                     "correction": split_group(group)[1], "rf_side": r.plane, "source_file": r.file,
                     "intensity_e10": r.intensity_e10, "midpoint_e-3": r["midpoint_e-3"],
                     "beam_present": None, "crates_saved": None})
    new = pd.DataFrame(rows)
    if path.exists():
        old = pd.read_csv(path, dtype={"beam_present": "object", "crates_saved": "object"}).set_index("timestamp")
        for col in ("beam_present", "crates_saved"):
            new[col] = new["timestamp"].map(old[col]) if col in old else None
    path.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(path, index=False)
    print(f"wrote {path} ({len(new)} cycles)")
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--group", nargs="*", help="groups of reference_shots.csv (default: all)")
    ap.add_argument("--table-only", action="store_true", help="only write the timestamp tables, no NXCALS")
    ap.add_argument("--force", action="store_true", help="re-fetch and overwrite")
    a = ap.parse_args()

    shots = pd.read_csv(SHOTS)
    groups = a.group or list(dict.fromkeys(shots.group))
    unknown = set(groups) - set(shots.group)
    if unknown:
        ap.error(f"unknown group(s) {sorted(unknown)}; known: {sorted(set(shots.group))}")
    tables = [build_table(g, shots) for g in groups]
    if a.table_only:
        return
    from fetch_data import fetch_table  # needs pysparkx only from here on
    for table in tables:
        fetch_table(table, force=a.force)


if __name__ == "__main__":
    main()
