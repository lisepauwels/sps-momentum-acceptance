"""Shared by config_plots.py and overview.py: load a config, normalise, actions, coupling line."""
import numpy as np


def load(file):
    d = dict(np.load(file))
    # model optics: only up to the first delta without stable optics
    g = d['opt_delta']
    i0 = np.argmin(abs(g))
    gaps = np.flatnonzero(np.diff(g) > 3e-4)
    first = max([i + 1 for i in gaps if i < i0], default=0)
    last = min([i + 1 for i in gaps if i >= i0], default=len(g))
    for k in ['opt_delta', 'opt_qx', 'opt_qy', 'opt_co', 'opt_W']:
        d[k] = d[k][first:last]
    d['n_alive'] = d['alive'].sum(axis=0)
    d['first_loss'] = int(np.argmax(d['n_alive'] < len(d['x'])))
    d['last'] = int(np.argmax(d['n_alive'] < 0.05 * len(d['x'])))      # plots stop when 5 % is left
    return d


def normalised(d, particle, stop):
    """(x, px, y, py) of one particle until turn stop: orbit subtracted, W^-1 at its own delta, [sqrt(um)]"""
    delta = d['delta'][particle, :stop].astype(float)
    z = np.array([d[c][particle, :stop] - np.interp(delta, d['opt_delta'], d['opt_co'][:, i])
                  for i, c in enumerate(['x', 'px', 'y', 'py'])])
    nearest = abs(d['opt_delta'][:, None] - delta).argmin(axis=0)
    return np.einsum('tab,bt->at', np.linalg.inv(d['opt_W'])[nearest], z) * np.sqrt(d['beta_gamma']) * 1e3


def actions(d, particles, stop):
    """Jx, Jy [um]: (2, particle, turn)"""
    J = np.zeros((2, len(particles), stop), dtype=np.float32)
    for i, n in enumerate(particles):
        x, px, y, py = normalised(d, n, stop)
        J[0, i] = (x**2 + px**2) / 2
        J[1, i] = (y**2 + py**2) / 2
    return J


def coupling_line(d, window=400, step=100):
    """
    Qx line in V / Qx line in H against delta of the sweep, from the mean power spectrum of the particles.
    Normalised with beta and alpha; the line includes its synchrotron sidebands (+- 0.03).
    """
    freq = np.fft.fftfreq(window)
    W = d['opt_W']
    rows = []
    for s in range(0, d['last'] - window, step):
        sel = d['alive'][:, s + window - 1]
        delta = d['delta'][sel, s:s + window].astype(float)
        delta_mid = d['delta_sweep'][s + window // 2]
        qx = np.interp(delta_mid, d['opt_delta'], d['opt_qx']) % 1
        line = {}
        for q, i in [('x', 0), ('y', 2)]:
            beta = np.interp(delta, d['opt_delta'], W[:, i, i]**2 + W[:, i, i+1]**2)
            alpha = np.interp(delta, d['opt_delta'], -W[:, i, i]*W[:, i+1, i] - W[:, i, i+1]*W[:, i+1, i+1])
            u = d[q][sel, s:s + window] - np.interp(delta, d['opt_delta'], d['opt_co'][:, i])
            pu = d['p' + q][sel, s:s + window] - np.interp(delta, d['opt_delta'], d['opt_co'][:, i+1])
            z = (u - 1j * (alpha*u + beta*pu)) / np.sqrt(beta)
            power = (abs(np.fft.fft(z * np.hanning(window), axis=1))**2).mean(axis=0)
            line[q] = np.sqrt(power[abs(freq - qx) < 0.03].sum())
        rows.append((delta_mid, line['y'] / line['x']))
    return np.array(rows).T
