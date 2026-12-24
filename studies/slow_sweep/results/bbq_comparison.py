"""
Waterfall of the simulated beam centre next to a measured BBQ shot, both with bbq_core.fft_waterfall (unchanged: Hann window, mean
removed, |FFT|), against delta. Copy of prototyping/emittance_exchange/rf_sweep/bbq_comparison.py for this study: negative side
only, and by default the same window and interval as the measurement (2048 turns, 25 ms), since the slow part of the MD-speed case
sweeps as the MD (0.031 Hz/turn). For the faster cases the same window covers 2 or 4 times more delta.

    python bbq_comparison.py combined/slow0.03125.npz Figures/slow0.03125 [--shot 20250616_152320] [--window-turns 2048]
    python bbq_comparison.py combined/slow0.03125.npz Figures/slow0.03125 --style waterfall

--style waterfall: both columns processed as waterfall.png of config_plots.py instead (256 turns every 32 turns, mean and linear
trend removed, Hann, zero-padded to 1024, colours over the full range of each panel); file bbq_comparison_waterfall_<case>.png.

Simulated signal: sum of the positions of the particles alive / number of particles at the start (a pickup sees position x
intensity). With 100 particles every loss is a step in this sum, which the real beam does not have: the weight of a particle goes
to 0 smoothly over its last --window-turns turns. Colours: the same number of decades below the maximum in all panels, the
maximum taken above a tune of 0.02 (without the synchrotron line).
delta: simulation from the RF frequency; measurement from the radial steering (config/md_20250616.py: 0 to -32 mm from 1515 to
3999 ms, delta = dR / 1100 m x 17.95^2).
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[4] / "data/bpms/bbq_framework"))
import bbq_core as B  # noqa: E402

F_RF, ETA, BETA0, DELTA0 = 200e6, 0.00179408, 0.99934547, 2.283e-4


class Simulated(B.Acquisition):
    """The simulated beam centre in the form of a BBQ acquisition (time 0 = start of the sweep)"""

    def __init__(self, d, frev_hz, taper):
        n, turns = d["alive"].shape
        lost = np.where(d["alive"][:, -1], turns + taper, d["alive"].sum(axis=1))
        self.n_turns = min(int(lost.max()), turns)            # survivors: until the last turn tracked
        self.first_ms, self.frev_hz = 0.0, frev_hz
        self.ms_tags = np.arange(int(turns / frev_hz * 1e3) + 2) * frev_hz / 1e3
        weight = np.clip((lost[:, None] - np.arange(turns)) / taper, 0, 1)
        weight = (1 - np.cos(np.pi * weight)) / 2
        self.raw = {plane: (weight * np.where(d["alive"], d[p], 0)).sum(axis=0)[:self.n_turns] / n * 1e6
                    for plane, p in (("H", "x"), ("V", "y"))}
        self.hz_per_turn = float(d["sweep_hz_per_turn"])
        self.delta_sweep = d["delta_sweep"] if "delta_sweep" in d else None      # older files: constant speed
        self.first_loss = float(self.delta(lost.min() / frev_hz * 1e3))

    def delta(self, t_ms):
        if self.delta_sweep is not None:
            return np.interp(np.asarray(t_ms) * self.frev_hz / 1e3, np.arange(len(self.delta_sweep)), self.delta_sweep)
        return DELTA0 - self.hz_per_turn * t_ms * self.frev_hz / 1e3 / (F_RF * BETA0**2 * ETA)


def waterfall_style(acq, plane, window=256, step_turns=32, pad=1024):
    """As waterfall() in emittance_exchange/results/config_plots.py: mean and linear trend removed, Hann, |rfft| zero-padded"""
    raw = acq.raw[plane]
    starts, t_ms = acq.windows(window, step_turns / acq.frev_hz * 1e3)
    t = np.arange(window) - (window - 1) / 2
    hann = np.hanning(window)
    spectra = np.empty((len(starts), pad // 2 + 1))
    for i, s in enumerate(starts):
        u = raw[s:s + window] - raw[s:s + window].mean()
        u = u - (u @ t) / (t @ t) * t              # the orbit moves during the sweep
        spectra[i] = np.abs(np.fft.rfft(u * hann, n=pad))
    return t_ms, np.fft.rfftfreq(pad), spectra


def delta_measured(t_ms):
    return -np.sign(sim.hz_per_turn) * np.clip((t_ms - 1515) / (3999 - 1515), 0, 1) * 32 / 1100e3 * 17.95**2


a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
a.add_argument("sim", type=Path)
a.add_argument("out_dir", type=Path)
a.add_argument("--shot", default="20250616_152320", help="measured shot of the chroma scan (NEG); default xi_x = 1")
a.add_argument("--window-turns", type=int, default=2048, help="simulation; the measurement always uses 2048")
a.add_argument("--interval-ms", type=float, default=25.0, help="simulation; the measurement always uses 25 ms")
a.add_argument("--decades", type=float, default=2.5)
a.add_argument("--style", choices=["bbq", "waterfall"], default="bbq")
args = a.parse_args()

side = "NEG"
meas = B.Acquisition(B.DATA_ROOT / "20250616/chroma_scan" / side / f"bbq_{args.shot}.parquet")
sim = Simulated(np.load(args.sim), meas.frev_hz, 256 if args.style == "waterfall" else args.window_turns)
fig, axes = plt.subplots(2, 2, figsize=(17, 10), sharex=True, sharey=True)
for col, (acq, name, window, interval, to_delta) in enumerate((
        (meas, f"BBQ {args.shot}", 2048, 25.0, delta_measured),
        (sim, args.sim.stem, args.window_turns, args.interval_ms, sim.delta))):
    for ax, plane in zip(axes[:, col], "HV"):
        if args.style == "waterfall":
            t_ms, freqs, spectra = waterfall_style(acq, plane)
        else:
            t_ms, freqs, spectra = B.fft_waterfall(acq, plane, window, interval)
        if acq is meas:
            keep = t_ms >= 1515
            t_ms, spectra = t_ms[keep], spectra[keep]
        z = np.log10(spectra + 1)
        if args.style == "waterfall":
            im = ax.pcolormesh(freqs, to_delta(t_ms), z, cmap="jet", shading="auto")
        else:
            top = z[abs(to_delta(t_ms)) < (5e-3 if side == "NEG" else 6e-3)][:, freqs > 0.02].max()
            im = ax.pcolormesh(freqs, to_delta(t_ms), z, cmap="jet", shading="auto", vmin=top - args.decades, vmax=top)
        fig.colorbar(im, ax=ax, label="log10(Amplitude)")
        if acq is sim:
            ax.axhline(sim.first_loss, color="w", ls="--", lw=1.2)
        ax.set_title(f"{name}, Q{plane}")
        ax.set_xlim(0, 0.5)
        ax.set_ylim(0, -5.8e-3 if side == "NEG" else 8.5e-3)
for ax in axes[:, 0]:
    ax.set_ylabel("δ of the sweep")
for ax in axes[1]:
    ax.set_xlabel("Fractional tune")
fig.tight_layout()
args.out_dir.mkdir(parents=True, exist_ok=True)
out = args.out_dir / f"bbq_comparison{'_waterfall' if args.style == 'waterfall' else ''}_{args.sim.stem}.png"
fig.savefig(out, dpi=200)
print(out)
