"""
Import the orbits fetched on SWAN (cells "2025 reference orbits" of
eos get_nxcals_data/BPMALPS_large_array_SWAN.ipynb) into the BPM framework data:

    <EOS>/orbit_2025/<md_date>/<group>/<name>/{bct,bpms_H,bpms_V}_<local ts>.parquet
        -> data/bpms/data/<md_date>/<group>/<name>/...

then fill beam_present / crates_saved of each timestamp table with data_treatment.assess_quality,
as fetch_data.py does. A cycle is copied when its three files are on EOS and it is not yet
complete locally (crates_saved != True), or with --force.

    python import_swan.py [--eos DIR] [--cycles FILE] [--force]
then: python analyse_orbits.py
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import pandas as pd

BPM_FRAMEWORK = Path("/Users/lisepauwels/phd/data/bpms/bpm_framework")
sys.path.insert(0, str(BPM_FRAMEWORK))
from bpm_core import data_treatment, io_data  # noqa: E402

EOS = Path("/Users/lisepauwels/mnt/eos/get_nxcals_data/orbit_2025")
KINDS = ("bct", "bpms_H", "bpms_V")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eos", type=Path, default=EOS)
    ap.add_argument("--cycles", default="cycles.csv", help="cycle list in --eos (default cycles.csv)")
    ap.add_argument("--force", action="store_true", help="copy even if the cycle is complete locally")
    a = ap.parse_args()
    cycles = pd.read_csv(a.eos / a.cycles, dtype=str)
    for (md, grp), sub in cycles.groupby(["md_date", "group"], sort=False):
        table = io_data.DATA_ROOT / md / grp / "timestamp_table.csv"
        df = pd.read_csv(table, dtype={"beam_present": "object", "crates_saved": "object"})
        n_new = 0
        for _, c in sub.iterrows():
            src = {k: a.eos / md / grp / c["name"] / f"{k}_{c['local_time']}.parquet" for k in KINDS}
            if not all(p.exists() for p in src.values()):
                continue
            i = df.index[df["timestamp"] == c["timestamp"]]
            if len(i) != 1:
                print(f"{md}/{grp} {c['timestamp']}: not (once) in {table}, skipped")
                continue
            i = i[0]
            if not a.force and str(df.at[i, "crates_saved"]) == "True":
                continue
            dst = io_data.data_dir(md, grp, c["name"])
            dst.mkdir(parents=True, exist_ok=True)
            for p in src.values():
                shutil.copy2(p, dst / p.name)
            bct = io_data.load_bct(md, grp, c["name"], c["local_time"])
            bpms = [io_data.load_bpms(md, grp, c["name"], c["local_time"], p) for p in io_data.PLANES]
            q = data_treatment.assess_quality(bct, bpms)
            df.at[i, "beam_present"] = not q["noisy_fill"]
            df.at[i, "crates_saved"] = q["n_bpm_crates_down"] == 0
            n_new += 1
            if q["bpm_crates_down"]:
                print(f"{md}/{grp}/{c['name']} {c['local_time']}: crates down {q['bpm_crates_down']}")
        df.to_csv(table, index=False)
        done = (df.beam_present.astype(str) == "True") & (df.crates_saved.astype(str) == "True")
        print(f"{md}/{grp}: imported {n_new}, complete {int(done.sum())}/{len(df)}")


if __name__ == "__main__":
    main()
