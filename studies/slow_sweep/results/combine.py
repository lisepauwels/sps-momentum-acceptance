"""
Combine the jobs of every case (speed) into one file: <out_dir>/<case>.npz

    python combine.py <jobs_dir> [out_dir]      jobs_dir: the EOS folder studies/slow_sweep (holds <case>/job_*/)

Particles of all jobs under each other, (particle, turn). Everything that is the same in all jobs is taken from the first one.
The (particle, turn) arrays are written job after job into the compressed file, so only one job is in memory at a time
(the whole MD-speed case would be about 20 GB). The result is a normal .npz: np.load(file)['x'].
"""
import sys
import zipfile
from pathlib import Path

import numpy as np

PER_TURN = ['x', 'px', 'y', 'py', 'zeta', 'delta', 'alive']
PER_PARTICLE = ['at_turn', 'at_element', 's', 'x_lost', 'y_lost', 'state']

jobs_dir = Path(sys.argv[1])
out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parent / 'combined'
out_dir.mkdir(parents=True, exist_ok=True)


def write(zf, name, array):
    with zf.open(f'{name}.npy', 'w', force_zip64=True) as fp:
        np.lib.format.write_array(fp, np.asanyarray(array), allow_pickle=False)


for case_dir in sorted(p for p in jobs_dir.iterdir() if p.is_dir() and any(p.glob('job_*/*.npz'))):
    files = sorted(case_dir.glob('job_*/rf_sweep_*.npz'))
    first = dict(np.load(files[0]))
    num_turns = len(first['delta_sweep'])

    # Small arrays of every job: check, and keep
    per_particle = {k: [] for k in PER_PARTICLE}
    seeds = []
    for f in files:
        with np.load(f) as j:
            if not np.allclose(j['delta_sweep'], first['delta_sweep'], atol=1e-7):
                raise ValueError(f'{f}: not the same sweep as {files[0]}')
            seeds.append(int(j['seed']))
            for k in PER_PARTICLE:
                per_particle[k].append(j[k])
    if len(set(seeds)) != len(seeds):
        raise ValueError(f'{case_dir.name}: the same seed twice')
    num_particles = sum(len(a) for a in per_particle['at_turn'])

    out = out_dir / f'{case_dir.name}.npz'
    with zipfile.ZipFile(out, 'w', compression=zipfile.ZIP_DEFLATED, allowZip64=True) as zf:
        for k in PER_TURN:
            dtype = first[k].dtype
            with zf.open(f'{k}.npy', 'w', force_zip64=True) as fp:
                np.lib.format.write_array_header_2_0(fp, {'descr': np.lib.format.dtype_to_descr(dtype),
                                                          'fortran_order': False, 'shape': (num_particles, num_turns)})
                for f, n in zip(files, per_particle['at_turn']):
                    with np.load(f) as j:
                        a = j[k]
                    if a.shape != (len(n), num_turns) or a.dtype != dtype:
                        raise ValueError(f'{f}: {k} has shape {a.shape}, {a.dtype}')
                    fp.write(np.ascontiguousarray(a).tobytes())
        for k in PER_PARTICLE:
            write(zf, k, np.concatenate(per_particle[k]))
        write(zf, 'seed', np.array(seeds))
        for k, v in first.items():
            if k not in PER_TURN + PER_PARTICLE + ['seed']:
                write(zf, k, v)
    print(f'{case_dir.name}: {len(files)} jobs, {num_particles} particles, {num_turns} turns, '
          f'{out.stat().st_size / 1e9:.2f} GB')
