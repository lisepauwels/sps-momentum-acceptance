"""
Copy of an output of sc_sweep.py where opt_* (optics used by the study post-processing: normalisation, Q(δ) curve,
search of the lines) are replaced by opt_*_sc (optics with the space-charge lenses, zero amplitude).

    python as_sc_optics.py <in.npz> <out.npz>
"""
import sys

import numpy as np

d = dict(np.load(sys.argv[1]))
for k in ['delta', 'qx', 'qy', 'co', 'W']:
    d[f'opt_{k}'] = d[f'opt_{k}_sc']
np.savez_compressed(sys.argv[2], **d)
