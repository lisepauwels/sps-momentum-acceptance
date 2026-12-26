"""
Combine the jobs of every case into <out_dir>/<case>.npz and <out_dir>/<case>_tbt.npz

    python combine.py <jobs_dir> [out_dir]      jobs_dir: the EOS folder studies/coupling_sweep (holds <case>/job_*/)

- per turn (n_alive, sum_*): added over the jobs (float64): the sums over all alive particles of the case;
- per particle (Jx, Jy, delta_block, alive_block, losses): the particles of all jobs under each other;
- turn by turn (tbt_*), in <case>_tbt.npz: the num_tbt particles of every job under each other, written job after job
  into the compressed file, so only one job is in memory at a time (1000 jobs x 5 particles x 107 900 turns is ~2 GB per
  coordinate); with the seeds and delta_sweep. Separate, so that the main file stays small (plots.py does not need it);
- everything that is the same in all jobs (optics, sweep, settings) from the first one; seeds of the jobs in `seeds`.
The result is a normal .npz: np.load(file)['Jx'].
"""
import sys
import zipfile
from pathlib import Path

import numpy as np

SUMMED = ['n_alive', 'sum_x', 'sum_px', 'sum_y', 'sum_py', 'sum_zeta', 'sum_delta', 'sum_X', 'sum_PX', 'sum_Y', 'sum_PY']
PER_PARTICLE = ['Jx', 'Jy', 'delta_block', 'alive_block', 'at_turn', 'at_element', 's', 'x_lost', 'y_lost', 'state']
TBT = ['tbt_x', 'tbt_px', 'tbt_y', 'tbt_py', 'tbt_zeta', 'tbt_delta', 'tbt_alive']

jobs_dir = Path(sys.argv[1])
out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parent / 'combined'
out_dir.mkdir(parents=True, exist_ok=True)


def write(zf, name, array):
    with zf.open(f'{name}.npy', 'w', force_zip64=True) as fp:
        np.lib.format.write_array(fp, np.asanyarray(array), allow_pickle=False)


for case_dir in sorted(p for p in jobs_dir.iterdir() if p.is_dir() and any(p.glob('job_*/*.npz'))):
    files = sorted(case_dir.glob('job_*/rf_sweep_*.npz'))
    first = np.load(files[0])
    sums = {k: first[k].astype(np.float64) * 0 for k in SUMMED}
    per_particle = {k: [] for k in PER_PARTICLE}
    seeds = []
    for i, f in enumerate(files):
        if i % 100 == 0:
            print(f'{case_dir.name}: job {i}/{len(files)}', flush=True)
        d = np.load(f)
        if not np.array_equal(d['delta_sweep'], first['delta_sweep']):
            raise SystemExit(f'{f}: other sweep than {files[0]}')
        for k in SUMMED:
            sums[k] += d[k]
        for k in PER_PARTICLE:
            per_particle[k].append(d[k])
        seeds.append(int(d['seed']))
    if len(set(seeds)) != len(seeds):
        raise SystemExit(f'{case_dir.name}: seeds not unique')

    out = out_dir / f'{case_dir.name}.npz'
    with zipfile.ZipFile(out, 'w', compression=zipfile.ZIP_DEFLATED, allowZip64=True) as zf:
        for k, v in sums.items():
            write(zf, k, v)
        for k, v in per_particle.items():
            write(zf, k, np.concatenate(v, axis=0))           # particle is the first axis
        write(zf, 'seeds', np.array(seeds))
        write(zf, 'num_particles', np.int64(sum(len(p) for p in per_particle['state'])))
        for k in first.files:
            if k not in SUMMED + PER_PARTICLE + TBT + ['seed', 'num_particles']:
                write(zf, k, first[k])
    # turn by turn: header for the whole array, then the bytes of every job
    out_tbt = out_dir / f'{case_dir.name}_tbt.npz'
    with zipfile.ZipFile(out_tbt, 'w', compression=zipfile.ZIP_DEFLATED, allowZip64=True) as zf:
        write(zf, 'seeds', np.array(seeds))
        write(zf, 'delta_sweep', first['delta_sweep'])
        for k in TBT:
            shape = (len(files) * first[k].shape[0], first[k].shape[1])
            with zf.open(f'{k}.npy', 'w', force_zip64=True) as fp:
                np.lib.format.write_array_header_2_0(
                    fp, {'descr': np.lib.format.dtype_to_descr(first[k].dtype), 'fortran_order': False, 'shape': shape})
                for f in files:
                    fp.write(np.ascontiguousarray(np.load(f)[k]).tobytes())
    print(f'{case_dir.name}: {len(files)} jobs, {sum(len(p) for p in per_particle["state"])} particles -> {out}, {out_tbt}',
          flush=True)
