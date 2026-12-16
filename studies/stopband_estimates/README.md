# Stopband estimates: tune sweeps towards Qx = 20, Qy = 20, Qx = 1/4, Qy = 1/3 (HTCondor)

The set-up of `prototyping/integer_stopband/run_stopband_sweep.py`, with four sweeps instead of one, on the
orbit-model2 lines, on HTCondor. Submission machinery copied from `studies/orbit_intensity_scans`.

| sweep | knob | from → to | resonance | turns |
|---|---|---|---|---|
| `qx0` | `qh_setvalue` | 20.13 → 20.00 | Qx = 20 | 3000 |
| `qy0` | `qv_setvalue` | 20.18 → 20.00 | Qy = 20 | 4154 |
| `qx4` | `qh_setvalue` | 20.13 → 20.26 | 4Qx = 81 | 3000 |
| `qy3` | `qv_setvalue` | 20.18 → 20.343 | 3Qy = 61 | 3769 |

Same rate for all (0.13 / 3000 turns); the other tune stays at its working point.

## What a job does (`scripts/script.py <case> <sweep>`)

1. Loads `data/lines/<case>.json`: copy of `sps-xsuite-model/orbit-model2/lines/<case>/step3a_q1_qr2.json`
   (operational correctors of the case, quad shifts fitted to its measured orbit, quad rolls `qr2` fitted on 19 Aug
   2026 to |C⁻| = 8.0e-3 and applied unchanged to every case). `none`: `orbit-model2/sps_inj_q20.json` + the `qr2`
   rolls (`data/quad_rolls_20260819.json`).
2. RF (only `actcse.31632`, 3 MV), May 2026 errors (mba/mbb b3 b5, qf/qd b4 b6).
3. Matches tune 20.13 / 20.18 and chroma ξ 0.505 / 0.300 (6d); the case's own optics and δ are not used.
4. TIDP, 2000 particles (matched Gaussian, 2 µm, σz = 0.224 m), knob swept linearly in time, scattering on.
5. Writes `death_turns_<case>_<sweep>.json`: settings, `optics_matched`, `at_turn`, `state` (≤ 0: lost), `delta`.

`jobs.yaml`: 12 cases (`none` + 11 orbits) × 4 sweeps × 10 jobs = 480 jobs, 20 000 particles per case and sweep.
Commented test entry (1 job) to submit first.

## Running (lxplus, from this folder on EOS)

```bash
./submit.sh        # env xcoll_0.11.4 from /eos/user/l/lpauwels/SimulationEnvs/, spools scripts + data
```

Output: `stopband_estimates/stopband_scan/job_<i>/death_turns_<case>_<sweep>.json`.

`data/lines/` is git-ignored (12 × 6 MB): copy again from orbit-model2 after re-running its steps:

```bash
M2=../../../sps-xsuite-model/orbit-model2
for c in $(ls $M2/lines); do [ -f $M2/lines/$c/step3a_q1_qr2.json ] && cp $M2/lines/$c/step3a_q1_qr2.json data/lines/$c.json; done
cp $M2/sps_inj_q20.json data/lines/none.json
```
