"""
Cycles of the 16 June 2025 chroma scan (no bump, no tune shift, xi = 0.5 / 0.7 / 1.0, DPpos and DPneg),
the shots of ../orbit_intensity_scans/results/md_20250616_intensity_vs_delta.json.

Cycle stamps: header.cycleStamp of the ALPS captures of that MD (sps_simulations/MD_data/20250616/bpm),
the capture right after each shot's BCT window start (full_overview.json). The debunched shots (second
shot of each set, left out in momentum_acceptance.ipynb) are listed but not fetched.

Writes
    shots.csv                                           all shots (plane, xi, cycle stamp, debunched)
    data/bpms/data/20250616/chroma_scan/timestamp_table.csv   cycles to fetch, names NEG / POS
    data/bpms/data/20250616/bad_bpms.json               the 2025 list (as 5 Sep - 17 Oct), if missing
    output/cycles_20250616.csv                          the same cycles, format of EOS orbit_2025/cycles.csv

    python make_cycles.py      (xcoll env: needs pyarrow)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
BPM_FRAMEWORK = Path("/Users/lisepauwels/phd/data/bpms/bpm_framework")
sys.path.insert(0, str(BPM_FRAMEWORK))
from bpm_core import io_data  # noqa: E402

MD_DATA = Path.home() / "sps_simulations/MD_data/20250616"
MD_CURVES = HERE.parent / "orbit_intensity_scans/results/md_20250616_intensity_vs_delta.json"
MD_DATE, GROUP = "20250616", "chroma_scan"
SELECTOR, CYCLE_LENGTH_S = "SPS.USER.MD2", 7.2      # as md_2025_offmom (only sets the query window)
SIDE = {"DPneg": "NEG", "DPpos": "POS"}
BAD_BPMS_2025 = {"BPH.62008.H": "faulty", "BPH.63008.H": "faulty", "BPH.63608.H": "offset"}


def capture_cycle_stamps():
    """{capture file time (local): cycleStamp (UTC)} of the captures of the MD"""
    out = {}
    for f in sorted((MD_DATA / "bpm" / SELECTOR).glob("*.parquet")):
        t = pd.to_datetime(f.stem, format="%Y.%m.%d.%H.%M.%S.%f")
        out[t] = f
    return out


def main():
    md = json.loads(MD_CURVES.read_text())
    captures = capture_cycle_stamps()
    times = pd.Series(sorted(captures))
    rows = []
    for plane, by_xi in md["curves"].items():
        for xi, shots in by_xi.items():
            for i, s in enumerate(shots):
                begin = pd.Timestamp(s["window_cet"][0])
                dt = times - begin
                near = times[(dt > pd.Timedelta(0)) & (dt < pd.Timedelta("15s"))]
                if len(near) != 1:
                    raise SystemExit(f"{plane} xi={xi} {begin}: {len(near)} captures within 15 s")
                col = "BPMALPS_1/CaptureAcquisition"
                h = pq.read_table(captures[near.iloc[0]], columns=[col]).to_pylist()[0][col]["header"]
                if h["selector"] != SELECTOR:
                    raise SystemExit(f"{begin}: selector {h['selector']}")
                ts = pd.Timestamp(h["cycleStamp"], unit="ns", tz="UTC")
                rows.append(dict(plane=plane, side=SIDE[plane], xi=float(xi), shot=i, window_start_cet=str(begin),
                                 cycle_stamp=str(ts), local_time=io_data.local_timestamp_from_utc(ts),
                                 debunched=s["debunched"], midpoint=s["midpoint"]))
    shots = pd.DataFrame(rows).sort_values("cycle_stamp", ignore_index=True)
    shots.to_csv(HERE / "shots.csv", index=False)

    use = shots[~shots.debunched]
    table = pd.DataFrame(dict(name=use.side, timestamp=use.cycle_stamp, local_time=use.local_time, selector=SELECTOR,
                              cycle_length_s=CYCLE_LENGTH_S, correction=GROUP, rf_side=use.side,
                              source_file=[f"xi_{x}_shot_{s}" for x, s in zip(use.xi, use.shot)],
                              xi=use.xi, midpoint=use.midpoint))
    path = io_data.DATA_ROOT / MD_DATE / GROUP / "timestamp_table.csv"
    if path.exists():   # keep the flags of cycles already imported
        old = pd.read_csv(path, dtype={"beam_present": "object", "crates_saved": "object"}).set_index("timestamp")
        for c in ("beam_present", "crates_saved"):
            table[c] = table.timestamp.map(old[c]) if c in old else None
    else:
        table["beam_present"] = table["crates_saved"] = None
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    bad = io_data.DATA_ROOT / MD_DATE / "bad_bpms.json"
    if not bad.exists():
        bad.write_text(json.dumps(BAD_BPMS_2025, indent=4) + "\n")

    (HERE / "output").mkdir(exist_ok=True)
    table.assign(md_date=MD_DATE, group=GROUP)[
        ["md_date", "group", "name", "timestamp", "local_time", "selector", "cycle_length_s", "correction",
         "rf_side", "source_file"]].to_csv(HERE / "output" / "cycles_20250616.csv", index=False)
    print(f"{len(shots)} shots, {len(use)} cycles to fetch (debunched left out) -> {path}")
    print(use.groupby(["plane", "xi"]).size().to_string())


if __name__ == "__main__":
    main()
