# Analysis of the coupling sweep (full run, 26 Dec 2026)

Checks and analyses of the combined results in `../combined/` (16 June 2025 orbit, BBQ-fitted tunes 20.133 / 20.204 and
chromaticities 0.93 / 0.23, |C−| 0.0058 / 0.0179 / 0.0279, 3 × 50 000 particles, full 3370 Hz sweep at MD speed).

Run any script from anywhere with the conda env `xcoll`, for example
`~/miniforge3/bin/conda run -n xcoll python spectral_lines.py`. Paths are set in `common.py` (relative to this folder). The
output of every script, as used in the tables below, is in `outputs/<script>.txt`.

| script | what |
|---|---|
| `common.py` | paths, cases, delta bins |
| `tunes_vs_bbq.py` | model tunes against the measured BBQ tunes, slow_sweep and this study |
| `distribution.py` | the initial bunch: different per job, σz, σδ, number of different loss turns |
| `loss_bursts.py` | the bursts in the losses against δ: where, at which tunes, on which aperture; also slow_sweep |
| `amplitude_vs_particles.py` | Qx line amplitude of the tests (50 particles) against the full run (50 000) |
| `synchrotron_tune.py` | Qs from the turn-by-turn particles and from the H spectrum |
| `spectral_lines.py` | which lines are in the H and V spectra, against the background |

## Start of the sweep against the BBQ points (`tunes_vs_bbq.py`)

Mean tunes per δ bin, NEG side of the BBQ (ξx knob 1.0). "before": slow_sweep (20.13 / 20.18, ξ 1.0 / 0.35); "now": this
study (20.133 / 20.204, ξ 0.93 / 0.23, fitted on the BBQ by `model_adapted.csv`).

| δ bin | BBQ Qx | Qx before | Qx now | BBQ Qy | Qy before | Qy now |
|---|---|---|---|---|---|---|
| 0…−1e-3 | 0.106 | 0.116 | 0.126 | 0.203 | 0.175 | 0.202 |
| −1…−2e-3 | 0.096 | 0.096 | 0.107 | 0.198 | 0.167 | 0.197 |
| −2…−3e-3 | 0.083 | 0.078 | 0.089 | 0.191 | 0.157 | 0.191 |
| −3…−4e-3 | 0.069 | 0.060 | 0.073 | 0.182 | 0.147 | 0.184 |
| −4…−5e-3 | 0.057 | 0.046 | 0.059 | 0.174 | 0.136 | 0.177 |

Qy now matches. Qx is now about 0.01–0.02 higher at the start: the BBQ fit uses both sides (NEG and POS) and leaves out Qx
near δ = 0, and the slope of Qx on the NEG side alone is about 12 against 17 in the model. Open: keep these lines, or refit
Qx / ξx to the NEG points only.

## Amplitude of the tests against the full run (`amplitude_vs_particles.py`)

Qx line (as in `compare.png`), median per δ bin, c0.02:

| | 0…−1e-3 | −1…−2e-3 | −2…−3e-3 | −3…−4e-3 | −4…−5e-3 |
|---|---|---|---|---|---|
| H, test (50 particles) | 9747 | 12394 | 10377 | 11287 | 13186 |
| H, full (50 000) | 299 | 321 | 354 | 333 | 305 |
| V, test | 2010 | 2215 | 1658 | 1679 | 1848 |
| V, full | 60 | 58 | 57 | 48 | 43 |

The ratio is 29–43, about √1000 = 32: the signal is Σx / N0 and its random (incoherent) part goes as σ / √N. So the Qx
line of the simulation is dominated by the random centroid of the finite number of particles.

## Particle distribution (`distribution.py`)

`scripts/script.py`: `np.random.seed(seed)` (seed = job number, 0–999), then
`xp.generate_matched_gaussian_bunch(nemitt_x=2e-6, nemitt_y=2e-6, sigma_z=0.224, num_particles=50, line=line)` on the 6D
line (3 MV at `actcse.31632`, TIDP installed). Same beam as slow_sweep and emittance_exchange.

Checked in `cminus_c0.02`:
- every job has a different bunch: the 5000 turn-by-turn particles all start at a different x;
- at turn 0, σz = 0.223 m and σδ = 1.13e-3;
- 49 993 of 50 000 lost, on 24 980 different turns.

## Loss bursts (`loss_bursts.py`)

The surviving fraction drops in steps: the losses come in bursts at certain δ of the sweep (peaks in bins of 5e-5).

| case | bursts at δ (×1e-3) | model Qx at the bursts | model Qy at the bursts |
|---|---|---|---|
| qr1 | −4.53, −4.93, −5.53, −6.33 | 0.058, 0.053, 0.045, 0.035 | 0.174, 0.170, 0.164, 0.155 |
| c0.02 | −4.48, −4.93, −5.48, −6.23 | 0.058, 0.052, 0.045, 0.035 | 0.175, 0.170, 0.165, 0.157 |
| c0.03 | −4.38, −4.78, −5.33, −6.08 | 0.059, 0.053, 0.045, 0.035 | 0.176, 0.173, 0.167, 0.160 |
| slow_sweep, MD speed (other tunes) | −2.58, −2.93, −3.28, −3.78, −4.33, −5.08 | | |

- The particles lost in a burst have their own δ close to the δ of the sweep at that moment.
- They are lost horizontally, at |x| ≈ 41.5 mm, almost all on `vcak.42501` (also `vcak.41101`, `vcak.12501`); |y| 2–6 mm.
- With more coupling the bursts move to slightly less negative δ, but sit at the same model Qx in all three cases. So they
  follow Qx(δ), not the bunch.
- In the MD the BCT goes down smoothly, so this is a difference between the model and the machine.

Not understood yet: 0.058, 0.052, 0.045, 0.035 are not obviously low-order resonances. Next step: tunes and amplitudes of
the turn-by-turn particles (`*_tbt.npz`) just before each burst, against the resonance lines.

## Synchrotron tune (`synchrotron_tune.py`)

From ζ of 200 turn-by-turn particles (first 4096 turns): median Qs = 0.0115 (5–95 %: 0.0088–0.0122, lower at large
amplitude). The strongest line between 0.003 and 0.03 in the H spectrum is at 0.0109: Qs. The parallel lines next to Qx and
Qy in the waterfalls are their synchrotron sidebands Q ± m·Qs.

## Lines in the spectra (`spectral_lines.py`)

Signal: H = Σx, V = Σy over all particles / N0. Windows of 2048 turns every 1024 (until 5 % is left), mean and linear trend
removed, Hann. Per window: amplitude at the line (largest |rfft| within 0.003 of the position from the model Qx, Qy at that
δ) / background (median of the spectrum between 0.3 and 0.45, away from all lines). A window only counts if no other line up
to third order and no sideband Qx ± m·Qs, Qy ± m·Qs (m = 1–4), Qs, 2Qs lies within 0.006 of the line. Labels as OMC:
(a, b) = a·Qx + b·Qy. A ratio of 1 is the background; "–" means no window was clean. Full numbers, with the number of clean
windows per bin, in `outputs/spectral_lines.txt`.

H, median ratio per δ bin (×1e-3):

| line | case | 0 … −1 | −1 … −2 | −2 … −3 | −3 … −4 | −4 … −5 |
|---|---|---|---|---|---|---|
| Qx (1,0) | all | 2500–3900 | 3800–5700 | 3200–4500 | 730–1040 | 240–280 |
| Qy (0,1) | qr1 | 428 | 455 | 152 | 22 | 10 |
| | c0.02 | 991 | 1177 | 606 | 156 | 23 |
| | c0.03 | 1292 | 927 | 1257 | 191 | 46 |
| 2Qy (0,2) | all | 17–24 | 19–32 | 14–17 | 4–6 | 2–3 |
| 3Qx (3,0) | all | ~3 | 1–3 | 1–2 | – | – |

V:

| line | case | 0 … −1 | −1 … −2 | −2 … −3 | −3 … −4 | −4 … −5 |
|---|---|---|---|---|---|---|
| Qy (0,1) | all | 4700–6100 | 4600–8300 | 6400–8200 | 6600–12000 | 2400–5100 |
| Qx (1,0) | qr1 | 74 | 135 | 227 | 367 | 144 |
| | c0.02 | 219 | 301 | 267 | 415 | 283 |
| | c0.03 | 325 | 487 | 526 | 354 | 254 |
| 3Qx (3,0) | all | 4–6 | 10–16 | 9–14 | (1–2 windows) | – |
| 2Qy (0,2) | qr1 | 1.2 | 1.4 | 1.7 | 3.4 | 2.5 |
| | c0.03 | 3.8 | 4.7 | 4.3 | 6.9 | 2.6 |

Interpretation:
- Qx in V and Qy in H come from the coupling: at the start of the sweep both grow with |C−| (Qx in V 74 → 219 → 325, Qy in H
  428 → 991 → 1292).
- 2Qy in H is clearly there (15–30× the background) until about −3e-3, and hardly changes with coupling. In OMC terms (0,2)
  in x is the line of f1002 (Qx − 2Qy) or f1020 (Qx + 2Qy), the normal sextupole driving terms.
- 3Qx in V is real but weak (10–16×, from −1e-3 to −3e-3), not larger with more coupling. (3,0) in y is the line of f0310
  (3Qx − Qy) or f3010 (3Qx + Qy).
- 2Qy in V is only 1–7× the background: slightly higher with more coupling (it could be the H 2Qy line coupled into V), but
  barely there.
- Without the clean-window cut, "3Qx" in V below −3e-3 reaches up to about 2000×, and "2Qx" in V around −2 to −3e-3 up to
  about 3000×: there these lines fall on Qy and its sidebands, so those values are not 3Qx or 2Qx.
