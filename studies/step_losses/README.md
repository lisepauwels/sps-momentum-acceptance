# step_losses: does a Qx spread remove the loss steps at MD speed?

At MD speed (0.03125 Hz/turn) the simulated losses come in steps: bursts where Qx − m·Qs = 20 (m = 6, 5, 4, 3 at
δ = −4.45, −4.95, −5.45, −6.15e-3 in `coupling_sweep/cminus_c0.02`). The BCT of the MD of 16 June 2025 goes down
smoothly. Hypothesis: in the machine a tune spread (e.g. from space charge) blurs the steps. This study adds a Qx spread
to the `cminus_c0.02` machine and measures whether the steps go away.

## What is known before this study (27 Dec 2026)

- The steps do not depend on the coupling: `cminus_qr1`, `cminus_c0.02` and `cminus_c0.03` (|C−| 0.006 / 0.018 /
  0.028) have the same steps, moved by about 0.1e-3.
- Nearly all losses are horizontal, x ≈ −41 mm, at a few `vcak` apertures.
- The steps get stronger as the sweep slows down (table below).
- The sextupole rolls don't matter at MD speed: `sext_roll_sweep/none` and `sr41` have the same contrast (0.59).

## Machine (`scripts/machine.py`, as `coupling_sweep`)

The `cminus_c0.02` machine of `coupling_sweep`, unchanged: the 16 June 2025 orbit (quad shifts and LSA correctors),
quad rolls `c0.02_qr1` (|C−| 0.0179), sextupole rolls `sr41`, May 2026 errors (mba/mbb, qf/qd), 3 MV on
`actcse.31632`. Matched to Qx 20.133, Qy 20.204, ξ 0.93 / 0.23. Bunch 2 µm, σz 0.224 m. Full MD sweep: 3370 Hz at
0.03125 Hz/turn (107 900 turns).

## The Qx spread

One Qx offset per job. The particles don't interact, so a spread over the 200 jobs is a spread over the particles.

- The line is matched once to the central tunes, as in `coupling_sweep`. The optics against δ (for the normalisation)
  and the sweep (`delta_sweep`) are computed on this central machine, so they are the same in every job.
- Then the job's offset is added with the tune knob, `qh_setvalue += qx_offset` (`set_qx_offset`), without rematching.
  The knob moves kqf and kqd by its calibrated response and leaves `qv_setvalue` alone.
- `qx_offset = default_rng(100000 + seed).normal(0, 1) * qx_rms`: a generator of its own, independent of the bunch
  (`np.random.seed(seed)`), so job `i` has the same bunch as job `i` of `cminus_c0.02`. Every `qx_rms` uses the same
  draws, scaled.
- Seeds 0–199 at 0.003: rms 0.00300, mean −0.00034, from −0.0073 (seed 175) to +0.0076 (seed 27); 67.5 / 96 / 100 %
  within 1 / 2 / 3σ.
- Knob check (±0.009, 3σ): Qx moves by ±0.0088 at δ = 0 and ±0.0093 at δ = −5e-3. Qy moves by 0.0002, ξx by 0.7 %;
  |C−|, Qs and the rms orbit don't change. So the actual rms is 0.0029–0.0031.
- Qx of a particle = `opt_qx(δ)` (central) + `qx_offset` of its job. Each job also saves its own twiss after the knob
  (`qx_job`, `qy_job`, `dqx_job`, `dqy_job`, `cminus_job`, `qs_job`).

Not the same as space charge for the centroid: direct space charge spreads the particles' tunes but leaves the coherent
tune at the bare value. Here the centroid is the sum over jobs with different Qx, so its Qx line is wider and lower
(over about ±0.003 instead of one peak).

## Jobs (`jobs.yaml`)

| case | qx_rms | jobs × particles | seeds |
|---|---|---|---|
| `qxspread_0.003` | 0.003 | 200 × 50 = 10 000 | 0–199 |

0.003 comes from an offline test: shifting the Qx of every lost particle of `cminus_c0.02` after the fact took the
contrast down by about 4×. Start with the largest value: if the steps survive 0.003, a smaller spread won't remove them.

    python scripts/script.py <coupling> <config> <seed> <num_particles> <qx_rms> [threads] [max_turns]

A job stops when all its particles are lost. The arrays keep their full length (0 after that), so the jobs still add up.
On HTCondor: one core, testmatch, about 10 h per job as in `coupling_sweep`.

## Output per job: `rf_sweep_<coupling>_<config>_qxrms<qx_rms>_seed<seed>.npz`

As `coupling_sweep` (sums per turn for the centroid, J per block, 5 particles turn by turn, losses, optics), plus
`qx_rms`, `qx_offset`, the job's twiss (`*_job`) and `last_turn`.

## Post-processing (`results/`)

Combine on lxplus, from `step_losses/results` on EOS:

    python combine.py ../studies/step_losses combined

As `coupling_sweep`, plus one value per job (in the order of `seeds`): `qx_offset`, `qx_job`, `qy_job`, `dqx_job`,
`dqy_job`, `cminus_job`, `qs_job`, `last_turn`. Then copy `combined/` to the local `results/combined/` and make every
figure locally:

    python results/plots.py results/combined results/Figures --cases qxspread_0.003
    python results/phase_space.py results/combined results/Figures --cases qxspread_0.003
    python results/contrast.py results/combined results/Figures --cases qxspread_0.003
    python results/centroid_tune_diagram.py results/combined results/Figures --cases qxspread_0.003

`plots.py` and `phase_space.py` are the `coupling_sweep` scripts (waterfalls of the centroid and of the particles, BBQ
comparison, emittances). They take the tunes from `opt_qx`, the central machine. `contrast.py` prints the contrast of
the cases and of the reference, and writes `survival.png` (surviving fraction against δ, all on the same axes).

**Reference:** `coupling_sweep/results/combined/cminus_c0.02.npz`, only its jobs with seed < 200 (same bunches, same
particle count). Same machine, no Qx offset.

## Step contrast (`results/contrast.py`, `step_contrast`)

One number for how much the loss curve looks like a staircase:

1. **Losses per slice:** each lost particle gets the δ of the sweep at the turn where it was lost. Count them in slices
   of 0.1e-3 from δ = −2e-3 to −10e-3: `h`.
2. **Smooth rate:** running mean of `h` over 7 slices (0.7e-3, about the gap between steps): `s`. It follows the loss
   curve but averages out the steps.
3. **Slices used:** those with `s` > 1 % of all particles (no tails).
4. **Contrast:** `std(h / s − 1)`, the typical relative deviation of the losses in a slice from the smooth rate.
   Steps give slices well above and well below the mean, so a large value.
5. **Noise:** `mean(1 / sqrt(s))`, the relative Poisson fluctuation per slice: the contrast of losses without steps.
   It falls with the number of particles (0.13 for 2 000, 0.06 for 10 000, 0.03 for 50 000). The contrast itself
   doesn't (`cminus_c0.02`: 0.59 with 50 000 and with 10 000).

So: contrast close to the noise means smooth losses, as in the MD. Contrast well above it means steps.

### Values (27 Dec 2026, from the local combined files)

| run | sweep speed (Hz/turn) | particles | contrast | noise |
|---|---|---|---|---|
| `emittance_exchange` `none` | 0.5 | 2 000 | 0.19 | 0.13 |
| `emittance_exchange` `sr41` | 0.5 | 2 000 | 0.18 | 0.13 |
| `slow_sweep` `slow0.125` | 0.125 | 10 000 | 0.35 | 0.06 |
| `slow_sweep` `slow0.0625` | 0.0625 | 10 000 | 0.59 | 0.06 |
| `slow_sweep` `slow0.03125` | 0.03125 | 10 000 | 0.95 | 0.06 |
| `coupling_sweep` `cminus_qr1` | 0.03125 | 50 000 | 0.54 | 0.03 |
| `coupling_sweep` `cminus_c0.02` | 0.03125 | 50 000 | 0.59 | 0.03 |
| `coupling_sweep` `cminus_c0.02`, seeds 0–199 | 0.03125 | 10 000 | 0.59 | 0.06 |
| `coupling_sweep` `cminus_c0.03` | 0.03125 | 50 000 | 0.68 | 0.03 |
| `sext_roll_sweep` `none` | 0.03125 | 5 000 | 0.59 | 0.09 |

`slow_sweep` sweeps at 0.5 Hz/turn to δ = −1e-3, then at the speed in its name. The handout of 27 Dec gave 0.71 for
`cminus_c0.02` and 0.40 / 0.67 / 1.10 for `slow_sweep`: about 15–20 % above these, probably other settings. The
order is the same. Compare with the numbers of this table.

## How to read the result

- Contrast of `qxspread_0.003` stays near 0.59: a fixed tune spread of this size doesn't explain the smooth MD losses.
  Next would be tune ripple or RF noise.
- Contrast falls towards the noise (0.06): a spread can hide the steps. That doesn't show the MD has one: next is
  whether space charge at the MD intensity (8.35e10) gives that spread, and a smaller `qx_rms` to see how much is
  needed.

## Tests (27 Dec 2026, local, conda env `xcoll`, 16 threads)

- `c0.02_qr1 sr41 0 50 0.003 16 2000`: runs, 71 s for 2000 turns (3.5 s per 100 turns), 0.34 MB.
- Seed 1 (offset −0.00457): job Qx 20.12849, Qy 20.20392, ξ 18.78 / 4.66 (central 18.72 / 4.65), |C−| 0.01789, Qs
  0.01235, rms orbit 1.72 / 0.84 mm. `qx_rms` 0: the job machine is the central one.
- `combine.py` on two 500-turn jobs: per-job values kept, central optics from the first job. `phase_space.py` and
  `contrast.py` run. `plots.py` needs longer files than 500 turns (its spectrum windows are empty).
- Not tested: the early stop, and `plots.py` on a full-length file.
