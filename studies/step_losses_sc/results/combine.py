"""
Combine the jobs of every case into <out_dir>/<case>.npz and <out_dir>/<case>_tbt.npz

    python combine.py <jobs_dir> [out_dir]      jobs_dir: the EOS folder studies/step_losses (holds <case>/job_*/)

- per turn (n_alive, sum_*): added over the jobs (float64): the sums over all alive particles of the case;
- per particle (Jx, Jy, delta_block, alive_block, losses): the particles of all jobs under each other;
- turn by turn (tbt_*), in <case>_tbt.npz: the num_tbt particles of every job under each other, written job after job
  into the compressed file, so only one job is in memory at a time (1000 jobs x 5 particles x 107 900 turns is ~2 GB per
  coordinate); with the seeds and delta_sweep. Separate, so that the main file stays small (plots.py does not need it);
- per job (one value per job, in the order of `seeds`): the Qx offset of the job and the tunes, chromaticities, |C-|,
  qs of its machine (qx_offset, qx_job, ...), and the last tracked turn (the jobs stop when all their particles are lost);
- everything that is the same in all jobs (central optics, sweep, settings) from the first one; seeds in `seeds`.
The result is a normal .npz: np.load(file)['Jx'].
"""
import sys
import zipfile
from pathlib import Path

import numpy as np

SUMMED = ['n_alive', 'sum_x', 'sum_px', 'sum_y', 'sum_py', 'sum_zeta', 'sum_delta', 'sum_X', 'sum_PX', 'sum_Y', 'sum_PY']
PER_PARTICLE = ['Jx', 'Jy', 'delta_block', 'alive_block', 'at_turn', 'at_element', 's', 'x_lost', 'y_lost', 'state']
PER_JOB = ['qx_offset', 'qx_job', 'qy_job', 'dqx_job', 'dqy_job', 'cminus_job', 'qs_job', 'last_turn']
TBT = ['tbt_x', 'tbt_px', 'tbt_y', 'tbt_py', 'tbt_zeta', 'tbt_delta', 'tbt_alive']

jobs_dir = Path(sys.argv[1])
out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parent / 'combined'
out_dir.mkdir(parents=True, exist_ok=True)


def write(zf, name, array):
    with zf.open(f'{name}.npy', 'w', force_zip64=True) as fp:
        np.lib.format.write_array(fp, np.asanyarray(array), allow_pickle=False)


def done(case):
    """Both output files there and readable: skip the case (rerun after a stop goes on where it was)."""
    try:
        for f in (out_dir / f'{case}.npz', out_dir / f'{case}_tbt.npz'):
            with zipfile.ZipFile(f) as zf:
                if 'seeds.npy' not in zf.namelist():
                    return False
        return True
    except (OSError, zipfile.BadZipFile):
        return False


def readable(f):
    try:
        with zipfile.ZipFile(f) as zf:
            return zf.testzip() is None
    except (OSError, zipfile.BadZipFile):
        return False


def combine(case_dir):
    files = sorted(case_dir.glob('job_*/rf_sweep_*.npz'))
    bad = [f for f in files if not readable(f)]
    if bad:
        print(f'{case_dir.name}: {len(bad)} unreadable job file(s) left out: ' + ', '.join(f.parent.name for f in bad),
              flush=True)
        files = [f for f in files if f not in bad]
    first = np.load(files[0])
    sums = {k: first[k].astype(np.float64) * 0 for k in SUMMED}
    per_particle = {k: [] for k in PER_PARTICLE}
    per_job = {k: [] for k in PER_JOB}
    seeds = []
    for i, f in enumerate(files):
        if i % 100 == 0:
            print(f'{case_dir.name}: job {i}/{len(files)}', flush=True)
        d = np.load(f)
        # the same sweep in every job; delta_sweep comes from each job's own twiss, so it can differ by rounding
        # (seen: 1.5e-9 out of 9.5e-3 between worker nodes)
        diff = np.max(np.abs(d['delta_sweep'] - first['delta_sweep']))
        if diff > 1e-7:
            raise ValueError(f'{f}: other sweep than {files[0]} (max difference of delta_sweep {diff:.2e})')
        if diff > 0:
            print(f'{case_dir.name}: {f.parent.name}: delta_sweep differs from {files[0].parent.name} by {diff:.1e} '
                  f'(rounding), kept', flush=True)
        for k in SUMMED:
            sums[k] += d[k]
        for k in PER_PARTICLE:
            per_particle[k].append(d[k])
        for k in PER_JOB:
            per_job[k].append(d[k])
        seeds.append(int(d['seed']))
    if len(set(seeds)) != len(seeds):
        raise ValueError(f'{case_dir.name}: seeds not unique')

    out = out_dir / f'{case_dir.name}.npz'
    with zipfile.ZipFile(out, 'w', compression=zipfile.ZIP_DEFLATED, allowZip64=True) as zf:
        for k, v in sums.items():
            write(zf, k, v)
        for k, v in per_particle.items():
            write(zf, k, np.concatenate(v, axis=0))           # particle is the first axis
        for k, v in per_job.items():
            write(zf, k, np.array(v))
        write(zf, 'seeds', np.array(seeds))
        write(zf, 'num_particles', np.int64(sum(len(p) for p in per_particle['state'])))
        for k in first.files:
            if k not in SUMMED + PER_PARTICLE + PER_JOB + TBT + ['seed', 'num_particles']:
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


failed = []
for case_dir in sorted(p for p in jobs_dir.iterdir() if p.is_dir() and any(p.glob('job_*/*.npz'))):
    if done(case_dir.name):
        print(f'{case_dir.name}: already combined, skipped', flush=True)
        continue
    try:
        combine(case_dir)
    except Exception as e:                       # one bad case must not stop the others
        failed.append(case_dir.name)
        print(f'{case_dir.name}: FAILED, {type(e).__name__}: {e}', flush=True)
        for f in (out_dir / f'{case_dir.name}.npz', out_dir / f'{case_dir.name}_tbt.npz'):
            f.unlink(missing_ok=True)
print('failed cases: ' + (', '.join(failed) if failed else 'none'), flush=True)
