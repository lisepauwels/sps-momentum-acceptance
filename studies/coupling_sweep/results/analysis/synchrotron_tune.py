"""Synchrotron tune: from zeta of 200 turn-by-turn particles of cminus_c0.02 (first 4096 turns), and the strongest line
between 0.003 and 0.03 in the H spectrum of the pickup-like signal."""
import numpy as np

from common import COMBINED, load

t = np.load(COMBINED / 'cminus_c0.02_tbt.npz')
z = t['tbt_zeta'][:200, :4096]
f = np.fft.rfftfreq(4096)
q = [f[1:][np.argmax(np.abs(np.fft.rfft(zz - zz.mean()))[1:])] for zz in z]
print(f'Qs from zeta: median {np.median(q):.5f}, 5-95 % {np.percentile(q, [5, 95]).round(5)}')
u = load('cminus_c0.02')['sum_x'][:4096]
u = u - u.mean()
sp = np.abs(np.fft.rfft(u * np.hanning(4096), n=16384))
ff = np.fft.rfftfreq(16384)
sel = (ff > 0.003) & (ff < 0.03)
print(f'strongest line in H between 0.003 and 0.03: {ff[sel][np.argmax(sp[sel])]:.5f}')
