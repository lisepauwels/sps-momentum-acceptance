# Orbit-model configurations: momentum acceptance (RF sweep)

Momentum-acceptance scans (RF sweep, TIDP installed, scattering on) of the SPS at injection with the
magnet errors of the orbit model (`sps-xsuite-model/orbit-model`): each configuration reproduces the
measured closed orbit of one MD (26 May, 19 Aug, 24 Aug 2026) with quad/sextupole shifts, and adds quad
and/or sextupole rolls (quad rolls fitted on 19 August to the measured |C⁻| = 8.0 ± 0.32e-3).

## Files

| | |
|---|---|
| `data/sps_inj_q20.json` | the line (same as `sps-xsuite-model/orbit-model/sps_inj_q20.json`) |
| `data/orbit_configs/<date>.json` | copies of `orbit-model/output/<date>/configs.json`, 40 configurations each |
| `scripts/script.py` | one job: `python scripts/script.py <date>/<config> <xi> <DPpos\|DPneg>` |
| `example.jobs.yaml` | the scan (120 configurations × 3 chromaticities × 2 planes × 50 jobs = 36000 jobs), and a commented test case (2 configurations, 1 chromaticity, 1 plane, 1 job each) to submit first |
| `submit.sh`, `submission_scripts/` | HTCondor submission (study name `orbit_intensity_scan`) |

## What a job does

1. Loads the line, installs the multipole errors (`error_variant_name = 'all'`).
2. Applies the configuration: shifts of the 216 main quads and 108 powered sextupoles (totals in m,
   doglegs included: set, never add), rolls (`rot_s_rad`), knobs; stops if an element is missing.
   Prints tunes, |C⁻| and orbit rms of the loaded machine.
3. Matches tune (20.13 / 20.18) and chroma (ξx = ξ + 0.005, ξy = ξ − 0.15), 6d; saves the matched optics
   (6d twiss: tunes, chroma, |C⁻|, orbit rms) as `optics_matched`. |C⁻| follows the chromaticity
   (sextupole feed-down of the orbit), e.g. 7.0e-3 at ξ = 0.5 and 9.0e-3 at ξ = 1.0 for
   `20260819/q1_s4__qr2_sr2`.
4. Installs the TIDP, generates the bunch, tracks 6000 turns with the RF sweep.
5. Writes `death_turns_<date>_<config>_xi_<xi>_tune_<qx>_<qy>_<plane>.json` (config, settings,
   `optics_matched`, `at_turn`).

RF: only `actcse.31632` is on (3 MV, 200 MHz). The fitted momentum offset δ of the configurations is not
used (tracking around δ = 0). After re-running the orbit model, copy the new `configs.json` files here.
