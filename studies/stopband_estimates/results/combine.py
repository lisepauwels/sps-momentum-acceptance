"""Combine the death turns of the HTCondor scan into one .json.gz per case and sweep (standard library only).

A case is one orbit-model2 case and one sweep: death_turns_<case>_<sweep>.json, sweep in qx0 / qy0 / qx4 / qy3.
combine_all() writes, for every case with new jobs, <out_dir>/<case>_<sweep>.json.gz with the settings of the jobs
(case, sweep, knob, q_start, q_end, resonance, dq_per_turn, num_turns, qx, qy, xi_x, xi_y, optics_matched),
jobs (job folders used) and at_turn, state, delta (all jobs), and keeps <out_dir>/combined_index.json, the jobs
combined per case (incremental: re-run while the scan is running).
"""

import gzip
import json
import os
import re
from pathlib import Path

PATTERN = re.compile(r"^death_turns_(?P<case>.+)_(?P<sweep>qx0|qy0|qx4|qy3)\.json$")
SETTINGS = ("case", "sweep", "knob", "q_start", "q_end", "resonance", "dq_per_turn", "num_turns",
            "qx", "qy", "xi_x", "xi_y", "optics_matched")


def scan_jobs(jobs_dir):
    # {<case>_<sweep>: [paths]} for all death_turns files of the job_* folders
    cases = {}
    for job in sorted(os.scandir(jobs_dir), key=lambda e: e.name):
        if not (job.is_dir() and job.name.startswith("job_")):
            continue
        for f in os.scandir(job.path):
            m = PATTERN.match(f.name)
            if m:
                cases.setdefault(f"{m['case']}_{m['sweep']}", []).append(Path(f.path))
    return cases


def combine_case(files):
    # merge the death_turns files of one case and sweep
    out = None
    for fp in sorted(files):
        with open(fp) as fid:
            d = json.load(fid)
        if out is None:
            out = {k: d[k] for k in SETTINGS} | {"jobs": [], "at_turn": [], "state": [], "delta": []}
        elif d["dq_per_turn"] != out["dq_per_turn"]:
            raise ValueError(f"{fp}: dq_per_turn {d['dq_per_turn']} != {out['dq_per_turn']}")
        out["jobs"].append(fp.parent.name)
        for k in ("at_turn", "state", "delta"):
            out[k].extend(d[k])
    return out


def load_index(out_dir):
    # {<case>_<sweep>: [jobs]} already combined in out_dir
    p = Path(out_dir) / "combined_index.json"
    return json.loads(p.read_text()) if p.exists() else {}


def combine_all(jobs_dir, out_dir, force=False, verbose=True):
    # (re)write the combined file of every case with new jobs (force: every case); returns the index.
    # The index is written after each case, so an interrupted run loses nothing.
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    index_file = out_dir / "combined_index.json"
    index = {} if force else load_index(out_dir)
    cases = scan_jobs(jobs_dir)
    n_new = 0
    for i, (stem, files) in enumerate(sorted(cases.items()), 1):
        jobs = sorted(p.parent.name for p in files)
        if index.get(stem) == jobs:
            continue
        with gzip.open(out_dir / f"{stem}.json.gz", "wt", encoding="utf-8") as fid:
            json.dump(combine_case(files), fid)
        index[stem] = jobs
        n_new += 1
        index_file.write_text(json.dumps(index, indent=1))
        if verbose:
            print(f"[{i}/{len(cases)}] {stem}: {len(jobs)} jobs", flush=True)
    index_file.write_text(json.dumps(index, indent=1))
    if verbose:
        print(f"{len(cases)} cases, {n_new} (re)combined, {sum(map(len, index.values()))} jobs in total")
    return index


def load_case(out_dir, case, sweep):
    # combined case, None if not combined yet
    p = Path(out_dir) / f"{case}_{sweep}.json.gz"
    if not p.exists():
        return None
    with gzip.open(p, "rt", encoding="utf-8") as fid:
        return json.load(fid)
