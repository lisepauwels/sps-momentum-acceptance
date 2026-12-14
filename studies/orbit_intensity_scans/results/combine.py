"""Combine the death turns of the HTCondor scan into one .json.gz per case (standard library only).

A case is one configuration, chromaticity and plane: death_turns_<date>_<config>_xi_<xi>_tune_<qx>_<qy>_<plane>.
combine_all() writes, for every case with new jobs, <out_dir>/<case>.json.gz with config, xi, qx, qy, plane,
sweep_per_turn, optics_matched, num_turns, jobs (job folders used) and at_turn (all jobs), and keeps
<out_dir>/combined_index.json, the jobs combined per case (incremental: re-run while the scan is running).
"""

import gzip
import json
import os
import re
from pathlib import Path

NUM_TURNS = 6000

PATTERN = re.compile(
    r"^death_turns_(?P<date>\d{8})_(?P<config>.+)_xi_(?P<xi>-?\d+(?:\.\d+)?)"
    r"_tune_(?P<qx>-?\d+(?:\.\d+)?)_(?P<qy>-?\d+(?:\.\d+)?)_(?P<plane>DPpos|DPneg)\.json$")


def case_stem(g):
    return f"death_turns_{g['date']}_{g['config']}_xi_{g['xi']}_tune_{g['qx']}_{g['qy']}_{g['plane']}"


def parse_stem(stem):
    # {date, config, xi, qx, qy, plane} of a case
    return PATTERN.match(stem + ".json").groupdict()


def scan_jobs(jobs_dir):
    # {case: [paths]} for all death_turns files of the job_* folders
    cases = {}
    for job in sorted(os.scandir(jobs_dir), key=lambda e: e.name):
        if not (job.is_dir() and job.name.startswith("job_")):
            continue
        for f in os.scandir(job.path):
            m = PATTERN.match(f.name)
            if m:
                cases.setdefault(case_stem(m.groupdict()), []).append(Path(f.path))
    return cases


def combine_case(files, num_turns=NUM_TURNS):
    # merge the death_turns files of one case
    out = None
    for fp in sorted(files):
        with open(fp) as fid:
            d = json.load(fid)
        if out is None:
            out = {k: d[k] for k in ("config", "xi", "qx", "qy", "plane", "sweep_per_turn", "optics_matched")}
            out |= {"num_turns": num_turns, "jobs": [], "at_turn": []}
        elif d["sweep_per_turn"] != out["sweep_per_turn"]:
            raise ValueError(f"{fp}: sweep_per_turn {d['sweep_per_turn']} != {out['sweep_per_turn']}")
        out["jobs"].append(fp.parent.name)
        out["at_turn"].extend(d["at_turn"])
    return out


def load_index(out_dir):
    # {case: [jobs]} already combined in out_dir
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


def load_case(out_dir, stem):
    # combined case, None if not combined yet
    p = Path(out_dir) / f"{stem}.json.gz"
    if not p.exists():
        return None
    with gzip.open(p, "rt", encoding="utf-8") as fid:
        return json.load(fid)
