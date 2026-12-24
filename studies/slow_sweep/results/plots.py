"""
Plots of one file (a job or a combined case), as in studies/emittance_exchange/results/config_plots.py, plus the centroid.

    python plots.py <file>.npz <figure dir>

From config_plots.py: losses, emittances, waterfall, phase spaces, tune diagram, bunch spectrum, tune diagram of the lines.
In the plots against delta: grey band from delta = -1.0e-3 to -2.5e-3 of the sweep (the slow part of emittance_exchange, around
2Qx - Qy); red band from where the first alive particle enters the Qx stopband (Qx - 20 < 0.04 at its own delta, model Q(delta),
as in emittance_exchange/loss_tunes.py); dashed line: first loss. Plots stop when 5 % is left.
Then prototyping/emittance_exchange_sc/centroid_plots.py (centroid tune diagram, waterfall, lines) and
prototyping/coherent_noise_sweep/coherent_lines.py (centroid lines against delta, next to the BBQ), into the same folder.
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'studies/emittance_exchange/results'))
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import config_plots as cp  # noqa: E402
from common import load  # noqa: E402

STOPBAND_QX = 0.04          # half width of the Qx = 20 stopband, from the stopband estimates
EXCHANGE = (-1.0e-3, -2.5e-3)   # grey band: the slow part of studies/emittance_exchange


def stopband_turn(d, chunk=500):
    """First turn at which an alive particle is in the Qx stopband at its own delta (particles in chunks: memory)"""
    hit = np.zeros(d['alive'].shape[1], dtype=bool)
    for i in range(0, len(d['delta']), chunk):
        qx = np.interp(d['delta'][i:i + chunk], d['opt_delta'], d['opt_qx'])
        hit |= (d['alive'][i:i + chunk] & (qx - 20 < STOPBAND_QX)).any(axis=0)
    return int(np.argmax(hit)) if hit.any() else len(hit) - 1


def delta_axis(ax, d):
    ax.axvspan(*EXCHANGE, color='0.9', zorder=0)
    ax.axvspan(d['stopband_entry'], d['delta_sweep'][-1], color='C3', alpha=0.08, zorder=0)
    ax.axvline(d['delta_sweep'][d['first_loss']], color='k', ls='--', lw=1)
    ax.set_xlim(d['delta_sweep'][0], d['delta_sweep'][d['last']])
    ax.set_xlabel('δ of the sweep')


cp.delta_axis = delta_axis

file = Path(sys.argv[1])
out = Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)

d = load(file)
d['stopband_entry'] = d['delta_sweep'][stopband_turn(d)]
print(f"stopband entered at delta = {d['stopband_entry']:.2e}")
cp.losses(d, out)
cp.emittances(d, out)
cp.waterfall(d, out)
cp.phase_spaces(d, out)
cp.tune_diagram(d, out)
cp.tune_diagram_lines_raw(d, out, *cp.bunch_spectrum_raw(d, out))
plt.close('all')
print(f'{file.name}: {len(d["x"])} particles, first loss at delta = {d["delta_sweep"][d["first_loss"]]:.2e}')

for script in ['prototyping/emittance_exchange_sc/centroid_plots.py', 'prototyping/coherent_noise_sweep/coherent_lines.py']:
    subprocess.run([sys.executable, str(ROOT / script), str(file), str(out)], check=True)
