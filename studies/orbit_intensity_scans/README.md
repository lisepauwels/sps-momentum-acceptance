# Orbit-model configurations: momentum acceptance (RF sweep)

Momentum-acceptance scans (RF sweep, TIDP installed, scattering on) of the SPS at injection with the
magnet errors of the orbit model (`sps-xsuite-model/orbit-model`): each configuration reproduces the
measured closed orbit of one MD (26 May, 19 Aug, 24 Aug 2026) with quad/sextupole shifts, and adds quad
and/or sextupole rolls (quad rolls fitted on 19 August to the measured |C⁻| = 8.0 ± 0.32e-3).

## Overview

The configs was to try out what effect each component had:

- Quad shift
- Sextupole shift
- Quad rolls (mainly higher coupling)
- Sextupole rolls (should trigger the 2qx-qy)

New meeting with Gianni suggested to put in the orbit corrector strengths as well, to make a more believable orbit, and that anyway it is the integer resonance that is important on the negative side. Still in progress to scan…

```
orbit_intensity_scans/  (EOS: /eos/user/l/lpauwels/Simulations/MomentumAcceptance/orbit_intensity_scans)
├── data/                         line + orbit-model configs (copied from sps-xsuite-model/orbit-model)
├── scripts/script.py             one HTCondor job: <date>/<config> <xi> <DPpos|DPneg>
├── submit.sh, submission_scripts/, example.jobs.yaml    HTCondor submission
├── studies/orbit_intensity_scan/config_scan/job_<i>/      raw job output: death_turns_*.json
├── helpers/                      copy of repo helper_functions/intensity_helpers
│                                 (midpoints_analysis, acceptance_centers, plot_helpers)
└── results/
    ├── combine.py                combination functions only (stdlib)
    ├── Figures.ipynb             combine new jobs + make all figures
    ├── md_20250616_intensity_vs_delta.json    MD 16 Jun 2025 chroma scan
    ├── combined/                 one <case>.json.gz per config/xi/plane + combined_index.json
    ├── midpoints.csv             delta_50 DPpos/DPneg, acceptance, centre per config and xi
    └── Figures/
        ├── intensity/            <date>_<config>.png   intensity vs delta, sim vs MD
        ├── midpoints/            <date>_<config>.png   |delta_50| vs xi
        ├── acceptance/           <date>_<config>.png   acceptance vs xi
        ├── center/               <date>_<config>.png   centre vs xi
        └── overview_midpoints_acceptance.png           all configs, MD bands
```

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

## Results

On EOS (`/eos/user/l/lpauwels/Simulations/MomentumAcceptance/orbit_intensity_scans`, the study folder the scan
was submitted from), run from `results/` (SWAN):

- `results/combine.py`: the combination functions only (standard library): `combine_all(jobs_dir, out_dir)` writes one
  `combined/<case>.json.gz` per configuration, ξ and plane, and `combined/combined_index.json` (incremental).
- `results/Figures.ipynb`: combines the new jobs (when `../studies/orbit_intensity_scan/config_scan` is there), then
  saves per configuration `Figures/intensity/`, `Figures/midpoints/`, `Figures/acceptance/`, `Figures/center/` (`<date>_<config>.png`, not
  shown) and `results/midpoints.csv`, and shows and saves the overview directly in `Figures/`
  (`overview_midpoints_acceptance.png`). Helpers: the repo's `helper_functions/intensity_helpers`, or on EOS their
  copy in `<study>/helpers/` (`midpoints_analysis`, `acceptance_centers`, `plot_helpers`; re-copy after changing them).

The EOS `results/` (`combined/`, `Figures/`, `midpoints.csv`) then replaces the local one.

MD: `results/md_20250616_intensity_vs_delta.json`, the 16 June 2025 chroma scan (BCT intensity vs δ per shot,
ξ = 0.5 / 0.7 / 1.0, DPpos / DPneg), made on SWAN by `momentum_acceptance_retrieve.ipynb` next to
`eos-collimation/MDs/SPS_collimation_and_losses/momentum_acceptance.ipynb` (same method as that notebook).
The debunched shots are left out; each curve starts at injection. MD midpoints: the 50 % midpoint of each shot.

`results/Presentation.ipynb` (local only: needs the repo, `studies/intensity_scan2` and the tune maps), on `combined/`,
into `Figures/presentation/`:
- `plot_single(config, xi, ...)`: one configuration at one ξ against the MD mean ± 1σ, δ₅₀ of each side marked, centre
  and acceptance written; `ref_curves=IS2_LINEAR[xi]`: the initial model (intensity_scan2, no errors) red dashed.
- `plot_single_qx(..., plane_q="x"|"y")`: the same against Q_x or Q_y through tune maps δ → (Q_x, Q_y)
  (`new_map="errors_only"`: map without orbit and rolls; `resonances=((m, n, p), ...)`).
- `plot_losses_tune_diagram(config, xi)`: the losses in the tune diagram.

Made for `20260526/q1__qr2` at ξ = 1.0 (36 / 50 jobs): δ₅₀ +6.82 / −3.75e-3 against MD +6.47 / −4.18e-3.
Tune maps: `python scripts/generate_tune_map.py <date>/<config> <xi> [--no-config]` from
`studies/orbit_intensity_scans/`, into `results/tune_maps/` (`.npz`, git-ignored: re-generate them).

Particles alive at the end (`at_turn == 6000`) are not counted as lost; the intensity is normalised to the
particles of the jobs combined so far. δ of the simulation: `df_to_delta(turn × |sweep_per_turn|)`.
`results/combined/` is git-ignored.
