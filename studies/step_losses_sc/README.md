# step_losses_sc: does the tune spread of space charge remove the loss steps at MD speed? (HTCondor)

`studies/step_losses` asks whether a lattice Qx spread removes the loss steps of `coupling_sweep/cminus_c0.02` at MD
speed. Here the spread comes from space charge: frozen lenses scheduled along the sweep, as in
`prototyping/emittance_exchange_sc` (`results_test_I8.35e10`). Prototyped locally in `prototyping/step_losses_sc`.
How the steps are measured (step contrast) and its values for the earlier runs: `studies/step_losses/README.md`.

## Machine and sweep: as `step_losses`

`scripts/machine.py` is the `step_losses` one: 16 June 2025 orbit (quad shifts and LSA correctors), quad rolls
`c0.02_qr1` (|C−| 0.0179), sextupole rolls `sr41`, May 2026 errors (mba/mbb, qf/qd), 3 MV on `actcse.31632`. Matched to
Qx/Qy 20.133 / 20.204, ξ 0.93 / 0.23. Bunch 2 µm, σz 0.224 m. Full MD sweep, 3370 Hz at 0.03125 Hz/turn (107 900
turns); a job stops when all its particles are lost. Same monitor, TIDP, scattering and output as `step_losses`. No Qx
offset.

## Space charge

- 540 xfields `SpaceChargeBiGaussian` lenses, intensity 8.35e10 (MD, SPS.USER.MD2), updated every block of 100 turns
  from the schedule `data/schedules/run0_c0.02.npz`:
  - centre: closed orbit at the δ of the sweep (twiss4d without lenses, δ grid of 2.5e-4);
  - size: σ = √(β(δ) ε(turn) + (D(δ) δ_rms(turn))²);
  - charge: intensity × surviving fraction (turn).
- The schedule is from `coupling_sweep/cminus_c0.02` (this machine without SC, MD speed), made with
  `prototyping/step_losses_sc/make_schedule.py` (table of its values in that README). Run 1 of the manual feedback.
- The bunch is matched without space charge, and the normalisation uses the optics without lenses (the BBQ sees the
  coherent tune, which direct space charge does not shift).
- Core tune shift with the lenses at the start: −0.0384 / −0.0585 (Laslett estimate: −0.037 / −0.057).
- Emittance and σz as all earlier runs (2 µm, 0.224 m), not the MD values (σz ≈ 0.30 m, about 1.2 µm), so the result
  compares with `cminus_c0.02` and `step_losses`.

## Jobs (`jobs.yaml`)

| case | schedule | intensity | jobs × particles | seeds |
|---|---|---|---|---|
| `sc_8.35e10` | `run0_c0.02` | 8.35e10 | 200 × 50 = 10 000 | 0–199 |

    python scripts/script.py <coupling> <config> <seed> <num_particles> <schedule> [intensity] [threads] [max_turns]

`<schedule>` `none`: the same without lenses. One core, testmatch. The seeds give the same bunches as jobs 0–199 of
`cminus_c0.02`.

`data/lines/` is git-ignored, and `data/schedules/*.npz` too (all `.npz` are): copy them from `studies/step_losses/data/lines/` and
`prototyping/step_losses_sc/schedules/`.

## Output per job: `rf_sweep_<coupling>_<config>_sc<schedule>_seed<seed>.npz`

As `step_losses` (sums per turn for the centroid, J per block, 5 particles turn by turn, losses, optics, the per-job
values), plus `sc`, `schedule`, `intensity`, `interactions`, `nemitt`, `sigma_z`, `sc_tune_shift` and the lens history
(`lens_turn`, `lens_delta`, `lens_sigma_x`, `lens_sigma_y`, `lens_intensity`).

## Post-processing (`results/`, the `step_losses` scripts)

Combine on lxplus, from `step_losses_sc/results` on EOS:

    python combine.py ../studies/step_losses_sc combined

Then copy `combined/` to the local `results/combined/` and make every figure locally:

    python results/plots.py results/combined results/Figures --cases sc_8.35e10
    python results/phase_space.py results/combined results/Figures --cases sc_8.35e10
    python results/contrast.py results/combined results/Figures --cases sc_8.35e10
    python results/centroid_tune_diagram.py results/combined results/Figures --cases sc_8.35e10

## Tests (27 Dec 2026, local, one core)

- `c0.02_qr1 sr41 0 50 run0_c0.02 8.35e10 1 200`: machine as `step_losses` (|C−| 0.01789, qs 0.01235), lens shift
  −0.0384 / −0.0585, 163 ms/turn on one core of the Mac, 54 kB.
- `... none ... 1 100`: no lenses, 156 ms/turn. The lenses add about 5 %.
- `combine.py` on the test job works.
- Expected on HTCondor: about 10–17 h per job (`coupling_sweep` without SC: 5–16 h), within testmatch.
- Not tested: the early stop, `plots.py` on a full-length file, and whether the node compiles the xfields kernels
  (if they are not prebuilt in the environment, the first minutes of a job go to compiling). Submit the test entry
  of `jobs.yaml` first.
