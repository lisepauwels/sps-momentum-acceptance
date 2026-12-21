"""
Combine the jobs of every config into one file: combined/<config>.npz

    python combine.py [jobs_dir]        (default: ../studies/emittance_exchange/rf_sweep)

Particles of all jobs under each other, (particle, turn). Everything that is the same in all jobs is taken from the first one.
"""
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PER_PARTICLE = ['x', 'px', 'y', 'py', 'delta', 'alive', 'at_turn', 'at_element', 's', 'state']

jobs_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / 'studies/emittance_exchange/rf_sweep'
out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / 'combined'
out_dir.mkdir(parents=True, exist_ok=True)

# {config: [files]}
files = {}
for f in sorted(jobs_dir.glob('job_*/rf_sweep_*_seed*.npz')):
    config = re.match(r'rf_sweep_(.+)_seed\d+', f.stem)[1]
    files.setdefault(config, []).append(f)

for config, config_files in files.items():
    jobs = [dict(np.load(f)) for f in config_files]
    seeds = [int(j['seed']) for j in jobs]
    if len(set(seeds)) != len(seeds):
        raise ValueError(f'{config}: the same seed twice, {seeds}')
    if any(not np.allclose(j['delta_sweep'], jobs[0]['delta_sweep'], atol=1e-7) for j in jobs):
        raise ValueError(f'{config}: the jobs do not have the same sweep')
    combined = jobs[0] | {k: np.concatenate([j[k] for j in jobs]) for k in PER_PARTICLE} | {'seed': seeds}
    np.savez_compressed(out_dir / f'{config}.npz', **combined)
    print(f'{config}: {len(jobs)} jobs, {len(combined["x"])} particles')
