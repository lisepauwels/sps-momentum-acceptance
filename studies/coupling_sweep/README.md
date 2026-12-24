# coupling_sweep: RF sweep at MD speed for three coupling levels

Does a larger |C-| bring the Qx line through more (in V, and its growth in H), as in the BBQ of the MD of 16 June 2025?

## Machine (`scripts/machine.py`)

- Orbit of 16 June 2025 (mean before the sweep of the 23 chroma-scan shots, LSA correctors + fitted quad shifts):
  `sps-xsuite-model/orbit-model2`, case `20250616_chroma_scan`, quad seed 1 (residual rms 0.67 / 0.34 mm).
- Quad rolls: one pattern (roll seed 18 of step 3b on 19 Aug 2026), scaled to |C-| = 0.008 (= baseline qr1), 0.02 and
  0.03 on 19 Aug. On the 16 June orbit: **0.0058, 0.0179, 0.0279** (`data/lines/20250616_<coupling>.json` =
  `orbit-model2/lines/20250616_chroma_scan/step3a_q1_<coupling>.json`). Rolls rms 53 / 533 / 930 urad: a way to set
  the coupling, not a model of the real quad tilts.
- Tunes and chromaticity of the MD (xi_x knob 1.0) fitted to the BBQ: Qx 20.133, Qy 20.204, xi 0.93 / 0.23.
- May 2026 errors, sextupole rolls sr41, TIDP, scattering; beam as in slow_sweep (2 um, sigma_z 0.224 m).
- Sweep: the full sweep of the MD, 3370 Hz (radial steering -32 mm, delta -9.4e-3), at 0.03125 Hz/turn (MD speed)
  from the start: 107 840 turns.

## Jobs (`jobs.yaml`)

3 cases (`cminus_qr1`, `cminus_c0.02`, `cminus_c0.03`) x 1000 jobs x 50 particles = 50 000 particles per case. Test
first: `test_qr1`, `test_c0.02`, `test_c0.03` (1 job each). Single core, testmatch.

    python scripts/script.py <coupling> <config> <seed> <num_particles> [threads] [max_turns]

## Output per job: `rf_sweep_<coupling>_<config>_seed<seed>.npz`

| | shape | |
|---|---|---|
| `n_alive`, `sum_{x,px,y,py,zeta,delta}`, `sum_{X,PX,Y,PY}` | (turn) | alive count and sums over the alive particles at the monitor (lsd.30105); X..PY: normalised (orbit at the particle's delta subtracted, W^-1, sqrt(um)). Centroid = sum / n_alive; pickup-like signal = sum / num_particles. Sums add over jobs. |
| `Jx`, `Jy`, `delta_block`, `alive_block` | (particle, block) | mean action [um] and delta over the alive turns of each block of 100 turns, number of alive turns |
| `tbt_{x,px,y,py,zeta,delta}`, `tbt_alive` | (5, turn) | every turn, the first 5 particles (0 once lost) |
| `at_turn`, `at_element`, `s`, `x_lost`, `y_lost`, `state` | (particle) | losses |
| `opt_*`, `delta_sweep`, `cminus`, ... | | optics vs delta at the monitor, sweep, settings |

The normalisation is the one of `studies/emittance_exchange/results/common.py`.
