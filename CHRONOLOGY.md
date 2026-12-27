# Chronology: what was tested, where, and what came out

The investigation of the BBQ data of the MD of 16 June 2025: during the RF sweep to negative δ, the Qx line grows
strongly in H and also appears in V (the "coupling increase"). The question is which effect in the machine does this,
since none of the simulations so far reproduces it. Branch `emittance-exchange`. Dates are 2026.

Each study has its own README with the details; this file says in which order things were tried and where to look.

## Before 21 Dec (from the git history)

| when | where | what |
|---|---|---|
| 27 Nov – 14 Dec | `studies/orbit_intensity_scans/` | RF-sweep intensity scans of the orbit-model configurations (HTCondor), against the MD |
| 30 Nov – 11 Dec | `studies/reference_orbits_intensity_scans/` | 2025 reference orbits: retrieval and matching |
| 8 Dec | `studies/20250616_orbit_scan/` | closed orbit of the 16 June 2025 chroma scan, matched in Xsuite |
| 11 Dec | `prototyping/integer_stopband/` | tune sweep towards the integer with orbits, stopband width (space-charge version: `archive_sc/`, local only) |
| 16 – 21 Dec | `studies/stopband_estimates/` | tune sweeps towards Qx = 20, Qy = 20, 4Qx = 81, 3Qy = 61 (HTCondor). On the May 2026 orbit: Qx = 20 stopband ≈ 0.04, Qy = 20 ≈ 0.075 |

## 21 Dec: emittance exchange, hypothesis 2Qx − Qy from sextupole rolls

- **Where:** `prototyping/emittance_exchange/` (`README.md`, `theory.md`), then `studies/emittance_exchange/` (HTCondor).
- **Idea:** rolled sextupoles have a skew part, which drives 2Qx − Qy (crossed at δ ≈ −1.77e-3). 50 random roll sets
  `sr1`…`sr50` (100 µrad rms), ranked by |h2001| ("skewness"): `sr41` strongest (2.68× median), `sr17` weakest.
- **Machine:** May 2026 orbit `20260526_dpp_0` (quad rolls `qr3`), May 2026 errors, Qx/Qy 20.133 / 20.204,
  ξ 0.93 / 0.23. The sweep is 0.5 Hz/turn (16× faster than the MD), 4× slower between δ = −1e-3 and −2.5e-3.
- **Single particles** (`roll_comparison/`, one-particle test): the 2Qx − Qy lines are already there without rolls.
  Realistic rolls (×1) change them by ≤ 1 %; only ×100 changes them visibly.
- **First 100-particle sweeps** (`prototyping/emittance_exchange/rf_sweep/`): the exchange is seen per particle along
  the 2Qx − Qy slope (−½); crossing 4× slower gives 1.7× more exchange.

## 22 Dec: full emittance_exchange scan (51 configs × 2000 particles)

- **Where:** `studies/emittance_exchange/results/` (`Figures/`, `overview_*.png`, `loss_tunes.png`).
- **Losses are the same for all 51 configs** (first loss δ ≈ −3.07e-3): the roll set doesn't matter for the losses.
- **Losses against Qx** (`loss_tunes.py`): computed at the particle's own δ, almost all losses fall inside the Qx
  stopband (Qx − 20 < 0.04). With the bunch δ they look spread from 0.075 down to 0.03.
- Overview of εx, εy, εx+εy, εx+2εy and ΔJ against skewness: `overview_*.png`.

## 22 Dec: space charge (prototype)

- **Where:** `prototyping/emittance_exchange_sc/`. The README explains the model choice (frozen, scheduled,
  quasi-frozen, PIC).
- **Question:** does space charge explain the stronger coupling? **Answer so far: no.** It raises the coupling per
  particle (up to 3× at 2e11) by pulling Qy − Qx closer. But that is 2–30× below the BBQ, and flat with δ, whereas the
  BBQ grows.
- Runs, all `sr41`:

  | run | folder | result |
  |---|---|---|
  | scheduled, 2e11, 50 particles | `results_test/` | first loss −2.45e-3 (no SC: −3.41e-3); strong tune shift |
  | the same, optics with the lenses in | `results_test_sc_optics/` | **wrong approach, dropped**: the BBQ measures the coherent (≈ bare) tune |
  | scheduled, 8.35e10, 50 particles | `results_test_I8.35e10/` | first loss −3.24e-3; cloud 0.01–0.04 below the bare tunes |
  | quasi-frozen, 8.35e10, 1000 particles | `results_quasi_n1000/` | centroid tune on the bare Q(δ); with unphysical kicks (see below) |

### What worked for the tune changes (for the next space-charge tests)

- **Scheduled frozen lenses** (`sc_sweep.py --sc scheduled --schedule schedules/run0_sr41.npz`):
  - 540 xfields `SpaceChargeBiGaussian` lenses with the real intensity, updated every 100 turns (`--update`).
  - Centre: the closed orbit at the δ of the sweep. The orbit moving by D·δ is the real problem of a plain frozen
    model, not the chromatic tune change.
  - Size: σ = √(β(δ) ε + (D(δ) δ_rms)²). Charge: intensity × surviving fraction. ε, δ_rms and the surviving fraction
    come from a run without space charge (`make_schedule.py`).
  - The per-particle tunes and the footprint are right: each particle sits between the bare and the core tune,
    depending on its amplitude, as the Laslett estimate says.
  - 50 particles per job is enough, as without SC: 4.1 min for the whole sweep on 12 threads (27 ms/turn).
- **Quasi-frozen** (`--sc quasi`, mean following): the only model that gives the centroid the right tune (the bare
  Q(δ), as the BBQ). But all particles must be in one job, because the lens centre is their mean: 1000 particles,
  70 min on 12 threads.
- **Don't reuse the kicks:** `--kick 0.1 --kick-every 500` shifted the whole bunch every 500 turns. That is unphysical
  and heated εx in steps, so the emittances of that run are not usable.
- **Match the tunes and chromaticity without the lenses.** The BBQ measures the coherent tune, which direct space
  charge doesn't shift. The bunch itself is matched without SC, so it starts slightly mismatched (εx 2.42 µm instead of
  2.0 in the 50-particle test).
- **MD beam** (NXCALS, SPS.USER.MD2, 16 June 2025 afternoon):
  - **Intensity:** 8.24–8.49e10, the BBQ shots at 8.24–8.36e10, so 8.35e10. This is now the default of `sc_sweep.py`.
  - **Bunch length:** ABWLM gives 3.98 ns, so σz ≈ 0.30 m (if 4σ), not the 0.224 m used in every run so far.
  - **Emittance:** about 1.2 µm (from `sps-offmom-scans`, not measured on that day); the runs used 2 µm.
  - **Bucket:** at 3 MV, the bucket half-height is 2.99e-3 (Qs 0.0124); the bunch (δ_rms 1.16e-3) already fills it.
- **Laslett core shift** at 8.35e10, 2 µm, σz 0.224 m: −0.037 in Qx and −0.057 in Qy. The shift scales exactly with
  1/σz, but only roughly with 1/ε, because D·δ_rms is most of σx.
- **Not in the model:** the skew field of a tilted (coupled) beam (the lenses are upright Gaussians), a self-consistent
  feedback (only by hand: run 0 → run 1 → run 2), and longitudinal space charge.

## 22 Dec: coherent dipole noise (prototype)

- **Where:** `prototyping/coherent_noise_sweep/` (`noise_sweep.py`, `coherent_lines.py`, `Figures/`).
- **What:** white dipole noise (0.002) every turn, `sr41`, 1000 particles; the centroid lines are normalised to
  δ in (−1e-3, 0], like the BBQ points.
- **Result:** noise does not reproduce the growth. The Qx line in H follows the BBQ up to δ ≈ −2.3e-3 (about 2×), then
  stays at 1.5–3× while the BBQ reaches 10–25×. Of all runs, this is where the Qx line in H matched the BBQ best
  (`coherent_lines_noise0.002_sr41_n1000_seed0.png`). The same without noise: `coherent_lines_sr41.png`.
- **BBQ split by plane:** the BBQ "coupling increase" is mostly the H oscillation itself growing (8×). The ratio
  A_V(Qx)/A_H(Qx) stays at 0.10–0.19.

## 23 – 24 Dec: slow sweep (sweep speed)

- **Where:** `studies/slow_sweep/` (HTCondor, combined 24 Dec on lxplus, plots locally).
- **What:** the emittance_exchange machine (May orbit, `qr3`, `sr41`) at **Qx/Qy 20.13 / 20.18, ξ 1.0 / 0.35** (LSA
  values, not the BBQ fit). 0.5 Hz/turn to δ = −1e-3, then 0.125 / 0.0625 / 0.03125 Hz/turn (MD speed) to 3000 Hz.
  3 cases × 10 000 particles.
- **Result:** stopband entered at ≈ −1.85e-3 at every speed. First loss at −2.22 / −1.96 / −1.68e-3 (fast → MD speed).
  The simulated Qx line in H grows 2–6×, the BBQ 10–25×. At MD speed it rises with about the BBQ's slope, 2–3× lower
  (`Figures/slow0.03125/coherent_lines_slow0.03125.png`). BBQ comparison figures (`bbq_comparison*.png`) in the same
  layout as the BBQ.

## 24 – 26 Dec: coupling sweep (MD orbit, three |C−|)

- **Where:** `studies/coupling_sweep/`; analysis in `results/analysis/` (README with the tables and conclusions).
- **Machine:** the 16 June 2025 orbit, matched in `sps-xsuite-model/orbit-model2`. Tunes and ξ fitted to the BBQ
  (20.133 / 20.204, 0.93 / 0.23). |C−| 0.0058 / 0.0179 / 0.0279 (`qr1`, `c0.02`, `c0.03`). Full 3370 Hz sweep
  (−32 mm) at MD speed, 107 840 turns. 3 × 50 000 particles. New output format: sums per turn (centroid), J per
  block, 5 particles turn by turn per job.
- **Results** (`results/analysis/README.md`, Conclusions 27 Dec):
  - More |C−| makes the coupling lines stronger from the start, not near the end: the late growth of the BBQ is not
    reproduced.
  - Losses come in bursts at the same model Qx (0.058, 0.052, 0.045, 0.035) for all couplings, mostly at
    `vcak.42501`. The MD BCT goes down smoothly.
  - The survivors at the end have left the bucket (coasting beam).
  - Lines: main ≫ coupling (Qy in H, Qx in V) > 2Qy in H > 3Qx in V > 2Qy in V.
  - Qy matches the BBQ. Qx is 0.01–0.02 too high near δ = 0, because the BBQ fit uses Qx only for |δ| > 2e-3.
- **27 Dec, per-particle tunes and harmonics** (`results/tunes.py`, `harmonics.py`, `crossings.py`,
  `harmonic_diagrams.py`; `analysis/particle_lines.py`, `resonance_combinations.py`, `loss_sidebands.py`):
  - The V lines moving towards Qy are Qy − Qx and Qy + Qx.
  - The bursts sit at integer synchrotron sidebands Qx − mQs = 20 (m = 6, 5, 4, 3, with each particle's own Qs).
    Combinations a·Qx + b·Qy + c·Qs near an integer at the bursts are no more frequent than by chance.
  - **Open:** which resonance causes the bursts.

## 26 – 27 Dec: sextupole roll sweep

- **Where:** `studies/sext_roll_sweep/` (combined on lxplus on 27 Dec, copied to `results/combined/`; figures in
  `results/Figures/`).
- **What:** the coupling_sweep machine at `c0.02_qr1`, with `none` and the 49 roll sets other than `sr41`. Each case
  has 100 jobs and 5000 particles (seeds 0–99). `sr41` = `coupling_sweep/cminus_c0.02` jobs 0–99 (linked as `sr41`).
- **Question:** do the roll sets change the losses, emittances and third-order lines?
- **First look:** `none` and `sr41` are nearly identical (2Qx − Qy crossed at −2.13e-3 in both). The comparison
  across all cases is still to do.

## Open questions and next steps

- What the BBQ's late coupling increase is: none of no SC, SC, noise, a slower sweep, more |C−| or sextupole rolls
  reproduces it so far.
- Which resonance causes the loss bursts. Proposed tests: change Qs (RF voltage) or Qy in a short run.
- The fit of Qx and the nonlinear chromaticity near δ = 0.
- Space charge with the MD beam (8.35e10, σz 0.30 m, ~1.2 µm), using scheduled lenses for the particles and
  quasi-frozen (without kicks) for the centroid.

## Workflow

HTCondor jobs on lxplus → combine on lxplus (EOS) → copy `results/combined/` to the local repo → all plots locally.
Never run plot or analysis scripts through the `~/mnt/eos` mount. Python: conda env `xcoll`.
