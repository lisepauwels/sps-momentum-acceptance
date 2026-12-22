# Emittance exchange: RF sweep with 50 sets of random sextupole rolls (HTCondor)

Question: do rolls of the sextupoles (skew sextupole field, drives 2Qx − Qy) change the emittance exchange during an RF sweep to
negative δ? Background, formulas and first tests: `prototyping/emittance_exchange/` (`README.md`, `theory.md`). Submission machinery
copied from `studies/stopband_estimates`.

**Status (21 Dec 2026):** scripts ready, no HTCondor results yet; the one-particle test (local) is done.

- **config:** `none` (no sextupole rolls) or one of the 50 sets `sr1`...`sr50` (random rolls of the 108 `lsf`/`lsd`, 100 µrad rms).
  `none` is the same machine otherwise: May 2026 orbit, quad rolls, errors and sextupoles are all in.
- **skewness:** |h2001| of the set (its 2Qx − Qy driving term) / median of the 50 sets. From 0.09 (`sr17`) to 2.68 (`sr41`).

## What a job does (`scripts/script.py <config> <seed> <num_particles>`)

1. Builds the machine (`scripts/machine.py`): `data/lines/20260526_dpp_0.json` (orbit of 26 May 2026, quad rolls `qr3`), RF (only
   `actcse.31632`, 3 MV), May 2026 errors (mba/mbb, qf/qd), the sextupole rolls of the config. Matched with the rolls in, to the
   tunes and chromaticities of the MD of 16 June 2025: 20.133 / 20.204, ξ 0.93 / 0.23.
2. Twiss against δ at the monitor (sextupole `lsd.30105`), to normalise the coordinates afterwards.
3. RF sweep of 3000 Hz, 0.5 Hz/turn, but 4 times slower between δ = −1.0e-3 and −2.5e-3 (2Qx − Qy is crossed at about −1.77e-3):
   about 9200 turns, slow from turn 879 to 5177. `RFSweep` only knows one speed, so its frequency shift is replaced by a
   piecewise linear function of time.
4. 50 particles (matched Gaussian, 2 µm, σz = 0.224 m; `<seed>` = random seed of the bunch), TIDP, scattering on.
5. Writes `rf_sweep_<config>_seed<seed>.npz`: x, px, y, py, δ, alive of every particle and turn, the δ of the sweep, the optics,
   and per particle where it was lost: `at_turn`, `at_element`, `s`, `state` (> 0 = survived the sweep).

`jobs.yaml`: 51 configs × 40 seeds = 2040 jobs of 50 particles, 2000 particles per config, 1 core per job. A job with 200 particles
took about 4 h on HTCondor (10 particles: 11 min), so 50 should take about 1 h. `$JOBID` is the seed: the same 40 seeds for
every config, so that differences come from the rolls and not from other particles. Commented test entry (1 job, 10 particles) to
submit first.

## Running (lxplus, from this folder on EOS)

```bash
./submit.sh        # env xcoll_0.13.3 (LCG_110) in /eos/user/l/lpauwels/SimulationEnvs/, built if it is not there; spools scripts + data
```

Output: `studies/emittance_exchange/rf_sweep/job_<i>/rf_sweep_<config>_seed<seed>.npz`.

`data/lines/` is git-ignored: copy again from orbit-model2 (from this folder):

```bash
mkdir -p data/lines
cp ../../../sps-xsuite-model/orbit-model2/lines/20260526_dpp_0/step3a_q1_qr3.json data/lines/20260526_dpp_0.json
```

| `data/` | |
|---|---|
| `sext_rolls.json` | the 50 sets and their skewness; rolls from `prototyping/emittance_exchange/sext_rolls.json` |
| `errors_20260526.json` | May 2026 error model (`md_20260526` in `sps-xsuite-model/fit_errors/nonlinear_error_models.json`) |
| `bbq/tune_diagram_xi1.csv` | measured lines of the MD of 16 June 2025, for the tune diagram |

## Post-processing of the jobs (`results/`)

Run from `results/`, in this order:

```bash
python combine.py               # all seeds of a config in combined/<config>.npz (not in git)
python config_plots.py all      # or one config: python config_plots.py sr41
python loss_tunes.py            # Qx at loss, bunch vs particle δ; writes combined/stopband_entry.npz (before overview.py)
python overview.py              # compares the configs
```

| in `results/Figures/` | content |
|---|---|
| `<config>/` | bunch spectrum, emittances, losses, normalised phase space (bunch and one particle), tune diagrams, waterfall |
| `overview_skewness.png` | skewness of every config by name, in the colours of the other overview plots |
| `overview_intensity.png`, `overview_emittances.png`, `overview_ex_plus_2ey.png`, `overview_ex_plus_ey.png`, `overview_tunes.png` | all configs against δ of the sweep, coloured by skewness (plasma); emittance plots: first loss dotted, red band from where the first particle is in the Qx stopband |
| `overview_dJ.png` | std of ΔJx, ΔJy per particle over the slow part, against skewness |
| `loss_tunes.png` | lost fraction against Qx − 20 at loss (at δ of the particle and of the bunch, stopband sweep of the same orbit); fraction alive and inside the stopband (Qx − 20 < 0.04) |

`combined/` and `Figures/` are made by the scripts; `Figures/` is in git.

## One-particle test (local, no sweep)

Which lines are in the spectrum of one particle, and do the rolls change them? 3σ in x and in y, 6000 turns, δ = 0, RF off.
Once at the tunes of the study (Qx 20.133) and once close to 2Qx − Qy (Qx 20.108, distance 0.005 instead of 0.055).

```bash
python scripts/one_particle.py 20.108           # from this folder: none and the 50 sets
python scripts/one_particle.py 20.108 x100      # sr41 and sr17 with rolls x100, only for overview_spectra
python results/one_particle_plots.py 20.108     # needs both
```

| in `results/one_particle/` | content |
|---|---|
| `overview_skewness_Qx<Qx>.png` | what the rolls (×1) add to the 2Qx − Qy lines, against skewness, all sets |
| `overview_spectra_Qx<Qx>.png` | spectra of the strongest (`sr41`) and weakest (`sr17`) set, rolls ×100, matched without sextupole rolls as in `prototyping/emittance_exchange/roll_comparison` |
| `spectrum_indiv_figs/` | spectrum of every config (×1) on top of `none` |
| `data/` | tracking data (not in git) |

Lines are labelled as in OMC: (a, b) = a Qx + b Qy.

| (−1, 1) line in x (2Qx − Qy) | Qx 20.133 | Qx 20.108 |
|---|---|---|
| `none` | 44.4 µm | 452 µm |
| most added by a set, ×1 (`sr41`) | 0.47 µm (1.1 %) | 5.0 µm (1.1 %) |
| `sr17` ×100 | 45 µm | 466 µm |
| `sr41` ×100 | 47 µm | 490 µm |

- What the rolls add is proportional to the skewness (correlation 0.97-0.98). "Added" includes the phase: the height of the line
  changes by at most 0.8 %, up or down.
- The line is already there without sextupole rolls, and grows as 1 / distance to the resonance. This test does not tell what drives
  it: coupling together with the normal sextupoles, or for example the vertical orbit.
- `sr41` ×100 also shifts the tunes a little (distance 0.0055 instead of 0.0050).
