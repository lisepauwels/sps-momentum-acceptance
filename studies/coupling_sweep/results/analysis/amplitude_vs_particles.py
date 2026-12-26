"""Qx line in the H and V spectra of the pickup-like signal (as compare.png of plots.py: windows of 256 turns, largest
|rfft| within 0.01 of the model Qx), median per delta bin: test_c0.02 (50 particles) against cminus_c0.02 (50 000).
The random centroid scales as 1 / sqrt(N): sqrt(1000) = 32."""
import sys

import numpy as np

from common import BINS, COMBINED, bin_label

sys.path.insert(0, str(COMBINED.parent))
import plots as P  # noqa: E402

rows = {}
for case in ['test_c0.02', 'cminus_c0.02']:
    d = P.load(COMBINED / f'{case}.npz')
    for plane in 'xy':
        delta, a = P.qx_line(d, plane)
        rows[case, plane] = [np.median(a[(delta <= hi) & (delta > lo)]) for hi, lo in BINS]
print('            ' + '  '.join(f'{bin_label(hi, lo):>11}' for hi, lo in BINS))
for plane in 'xy':
    for case in ['test_c0.02', 'cminus_c0.02']:
        print(f"{'H' if plane == 'x' else 'V'} {case:13}" + '  '.join(f'{v:11.1f}' for v in rows[case, plane]))
    print(f"{'H' if plane == 'x' else 'V'} ratio        " + '  '.join(
        f'{a / b:11.1f}' for a, b in zip(rows['test_c0.02', plane], rows['cminus_c0.02', plane])))
