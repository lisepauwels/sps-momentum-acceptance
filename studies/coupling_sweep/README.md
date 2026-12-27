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

Test (24–25 Dec 2026, cluster 21437521): 10.2–10.4 h per job (1 core), 0.8 GB memory, 10.2–10.6 MB per output; all
particles lost by turn 78 800. Full run: 3000 jobs, about 31 000 core-hours, about 10.5 GB per case on EOS.

## Post-processing

Combine on lxplus (EOS directly; through the mount it is slow), from `coupling_sweep/results` on EOS:

    python combine.py ../studies/coupling_sweep combined

Per case `combined/<case>.npz` (sums per turn, J per block, losses; ~0.3 GB) and `combined/<case>_tbt.npz` (the 5
particles per job turn by turn; ~6.5 GB). About 15 min per case. Then copy `combined/` from EOS to the local
`results/combined/` and make every figure locally on that copy (never through the `~/mnt/eos` mount, which is slow;
plots.py needs `phd/data/bpms/bbq_framework`):

    python results/plots.py results/combined results/Figures --cases cminus_qr1 cminus_c0.02 cminus_c0.03
    python results/plots.py results/combined results/Figures --cases test_qr1 test_c0.02 test_c0.03 --compare-name compare_tests

Figures per case: losses, emittances (mean J per block, the particles alive when 70 % is left), waterfall of the
pickup-like signal, BBQ comparison (bbq and waterfall style; one colour scale for all simulated panels, one for the
BBQ); `compare/compare.png`: the cases together, with the amplitude of the Qx line in H and V and the BBQ points. From the `_tbt` files
(`python results/phase_space.py results/combined results/Figures --cases ...`, run locally on the copied files):
`phase_space_particle.png` (longest-living particle that stays in the bucket), `phase_space_particle_unbunched.png`
(longest-living particle that leaves the bucket) and `phase_space_bunch.png` (the 5000 turn-by-turn particles every 100
turns): X-PX, Y-PY and zeta against delta - delta_sweep, coloured by turn.

Full run (cluster 21437642, 25 Dec 11:12 → 26 Dec 04:38): 3000 jobs, all return value 0, 5.3–16.4 h, 650–810 MB.
Combined 26 Dec (lxplus).
