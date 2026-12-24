# Slow sweep: does the speed of the RF sweep change the coupling seen in the BBQ? (HTCondor)

In the BBQ data of the MD of 16 June 2025 the Qx line grows during the RF sweep, also in the vertical plane. The simulations of
`studies/emittance_exchange` (0.5 Hz/turn, 4 times slower around 2Qx − Qy) do not show this. The MD swept at about 0.031 Hz/turn.
This study sweeps slower, at three speeds, on one machine.

Machine as in `studies/emittance_exchange` (`scripts/machine.py`): `data/lines/20260526_dpp_0.json` (May 2026 orbit, quad rolls `qr3`),
RF only `actcse.31632` at 3 MV, May 2026 nonlinear error model (mba/mbb, qf/qd), sextupole rolls `sr41`. Matched to
**Qx 20.13, Qy 20.18, ξx 1.0, ξy 0.35**.

## What a job does (`scripts/script.py <config> <seed> <num_particles> <slow_hz_per_turn> [threads]`)

1. Builds and matches the machine; twiss against δ at the monitor (sextupole `lsd.30105`), to normalise afterwards.
2. RF sweep of always the full **3000 Hz**: 0.5 Hz/turn until δ = −1.0e-3 (about 440 Hz, 880 turns), then `<slow_hz_per_turn>`
   until the end. The tracking does not stop when the particles are lost.
3. 50 particles (matched Gaussian, 2 µm, σz = 0.224 m; `<seed>` = random seed), TIDP, scattering on. One core on HTCondor; `[threads]` (default 1) for a local OpenMP run.
4. Writes `rf_sweep_<config>_slow<speed>_seed<seed>.npz` (compressed):
   - every turn, at the monitor: `x`, `px`, `y`, `py`, `zeta`, `delta` (float32), `alive` (bool, = turn < `at_turn`)
   - every particle, where it was lost: `at_turn`, `at_element`, `s`, `x_lost`, `y_lost`, `state` (> 0 = survived)
   - the sweep (`delta_sweep`, speeds, `slow_start`), tunes, chromaticities, optics at the monitor against δ.

## Jobs (`jobs.yaml`)

| case | slow speed (Hz/turn) | vs MD | turns | jobs × particles |
|---|---|---|---|---|
| `slow0.125` | 0.125 | 4× faster | about 21 400 | 200 × 50 |
| `slow0.0625` | 0.0625 | 2× faster | about 41 800 | 200 × 50 |
| `slow0.03125` | 0.03125 | MD speed | about 82 800 | 200 × 50 |

Same 200 seeds in every case. One core per job with the default 3 GB (a job needs about 2 GB at MD speed: 1.0 GB for the
monitor, 248 bytes per particle and turn), flavour testmatch (3 days). Expected from the single-core timings of
`studies/emittance_exchange` (7–8 ms per particle and turn): about 9 h for a job at MD speed. Not measured yet: submit the
test entry of `jobs.yaml` first (1 job, MD speed).

Size per job, before compression: 25 bytes per particle and turn, 104 MB at MD speed. Per case of 10 000 particles: 5.3, 10.5 and
20.7 GB before compression.

## Running (lxplus, from this folder on EOS)

```bash
./submit.sh        # env xcoll_0.13.3 in /eos/user/l/lpauwels/SimulationEnvs/; spools scripts + data
```

Output: `studies/slow_sweep/<case>/job_<i>/rf_sweep_sr41_slow<speed>_seed<i>.npz`.

`data/lines/` is git-ignored: copy again from orbit-model2 (from this folder):

```bash
mkdir -p data/lines
cp ../../../sps-xsuite-model/orbit-model2/lines/20260526_dpp_0/step3a_q1_qr3.json data/lines/20260526_dpp_0.json
```

## Post-processing (`results/`)

```bash
python combine.py <EOS study folder>/studies/slow_sweep [out_dir]     # one <case>.npz per speed, one job in memory at a time
python plots.py combined/<case>.npz Figures/<case>                   # config_plots.py figures + centroid figures + BBQ lines
python bbq_comparison.py combined/<case>.npz Figures/<case>          # waterfall next to the BBQ shot, same window (2048) and interval (25 ms)
python bbq_comparison.py combined/<case>.npz Figures/<case> --style waterfall   # both processed as waterfall.png (256 turns, full colour range)
```

`plots.py`: grey band δ = −1.0e-3 to −2.5e-3 (the slow part of `emittance_exchange`), red band from where the first alive particle
enters the Qx stopband (Qx − 20 < 0.04), dashed line first loss. `bbq_comparison.py` needs `~/phd/data/bpms/bbq_framework`. With
the 2048-turn window the simulated waterfall starts only at δ ≈ −1e-3: the fast part before (880 turns) is shorter than one window.
