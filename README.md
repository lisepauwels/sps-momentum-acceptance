# sps-momentum-acceptance

Code and study structure for the SPS momentum-acceptance work.

**Data** (HTCondor simulation outputs) live in the companion GitLab repo `sps-simulations`.
**Reference files** (SPS line JSON, small static data) are committed here under `data/`.

**Chronology of the 16 June 2025 BBQ / coupling investigation** (what was tested where, results, open questions): `CHRONOLOGY.md`.

## Repository layout

```
sps-momentum-acceptance/
  config/
    paths.example.yaml     path config template — copy to paths.yaml and fill in your local paths
    paths.yaml             your local absolute paths (not committed)
  data/
    sps_with_aperture_inj_q20_beam_sagitta4.json   SPS line with aperture (from sps-xsuite-model)
    sps_q20_inj.json                               SPS line without aperture
  helper_functions/
    load_paths.py          reads config/paths.yaml
    ApertureCalculator.py  geometric aperture extents from line elements (see below)
    intensity_helpers/     midpoint extraction, intensity loss, acceptance, optics helpers
    tune_diagram_helpers/  tune-scan workflow: TuneScan, PlotTuneMaps, PlotMDIntensity,
                           workflow_common, tune_diagram, aperture_table
  studies/
    intensity_scan2/       chromaticity scan study
    offmom_bump_scans/     off-momentum bump scan study
    tune_diagram_variations/
    plots_md_intensity/    MD intensity overlay plots
    orbit_intensity_scans/ RF-sweep scans of the orbit-model configurations (HTCondor), results/ notebook
    stopband_estimates/    tune sweeps towards Qx = 20, Qy = 20, 4Qx = 81, 3Qy = 61 on the orbit-model2 cases
                           (HTCondor), results/ notebook
    emittance_exchange/    RF sweep across 2Qx − Qy with 50 sets of random sextupole rolls (HTCondor), one-particle spectra
    reference_orbits_intensity_scans/  2025 reference orbits: retrieval and orbit matching
    20250616_orbit_scan/   closed orbit of the 16 Jun 2025 chroma scan, matched in Xsuite, vs the 2026 dates
  prototyping/
    new_model_sweeps/      new fitted error model sweep maps and plots
    coupling_tests/        octupole / quad-shift orbit-distortion studies (see below)
    integer_stopband/      tune sweep towards the integer with orbits, twiss scan, stopband width
                           (archive_sc/, space charge: local only, ignored)
    emittance_exchange/    sextupole rolls and 2Qx − Qy: theory, ranking of the roll sets, first RF sweeps
    tests/                 exploratory scripts
  sps-chromaticity-maps/   canonical chromaticity map store (.npz) and plot outputs
  SweepTrajectoryMaps/     non-chromaticity sweep maps
  tune_scan_workflow/      legacy location — scripts migrated to helper_functions/tune_diagram_helpers/
  markdown_legacy/         archived notes
```

## Quick start

Copy the path config and fill in your local paths:
```bash
cp config/paths.example.yaml config/paths.yaml
```

The minimum required key is `sps_simulations_data_root` — the absolute path to your local clone
of the `sps-simulations` CERN GitLab repo (e.g. `~/phd/data/sps-simulations`).
Everything else has a sensible default.

## Where to find things

### Tune-diagram workflow

Canonical location: `helper_functions/tune_diagram_helpers/`

| Script | Purpose |
|--------|---------|
| `TuneScan.py` | Generate tune maps (.npz) |
| `PlotTuneMaps.py` | Replot sweep figures from saved maps |
| `PlotMDIntensity.py` | Compare MD intensity data with saved maps (plot 2: `show_working_points` / `show_thresholds` flags) |
| `workflow_common.py` | Scan definitions, map roots, naming rules |
| `tune_diagram.py` | TuneDiagram and TuneMap classes |
| `generate_single_machine_tune_map.py` | Single working-point machine map |
| `aperture_table.py` | `build_aperture_table(line)` — aperture-limited δ search input (see below) |

### Aperture table (δ-limit search)

`SweepTrajectory.find_delta_limit` (in `tune_diagram.py`) needs an aperture table with
`.x_aper_low` / `.x_aper_high` per line element to find the max |δ| before the closed orbit
hits the aperture. `line.get_aperture_table()` requires a JIT-compiled tracking kernel and can
fail with `PrebuiltKernelNotFoundError` depending on the xtrack build/config — it also only
measures on a 1mm grid. `build_aperture_table(line)` in `helper_functions/tune_diagram_helpers/aperture_table.py`
replaces it: reads aperture geometry directly off each `Limit*` element via
`helper_functions/ApertureCalculator.py` (copied from `~/sps_simulations/aperture_tools`),
no tracking or compilation needed. Validated within 1mm of the real tracking-based table for
97% of the line; the remaining ~2.6% (movable-device housings — beam stoppers, septa,
scrapers near injection/extraction: `bsmh`, `vecl`, `vvsf`, `vcaq`) can be off by 5-12cm since
those devices' alignment shifts aren't captured by the housing geometry alone. Used by
`TuneScan.py`, `studies/intensity_scan2/generate_intensityscan2_missing_without_errors_maps.py`,
and `prototyping/new_model_sweeps/generate_sweep_map.py`.

### Intensity helpers

`helper_functions/intensity_helpers/` — midpoint extraction, intensity loss, acceptance centres, beta analysis.

### IntensityScan2

`studies/intensity_scan2/` — chromaticity scan study comparing simulation with MD data.

| Script | Purpose |
|--------|---------|
| `generate_figures.py` | **Main entry point** — regenerates all figures |
| `figures.ipynb` | Interactive version of generate_figures.py (inline plots) |
| `generate_intensityscan2_missing_without_errors_maps.py` | Generate sweep maps for study chroma points |
| `plot_*.py` | Individual figure scripts (called by generate_figures.py) |
| `data/midpoints_MD.json` | Real machine δ₅₀ midpoints from 2025-06-16 MD |
| `plot_presentation_md_vs_no_errors.py` | Two presentation figures: MD mean ± 1σ per ξ, then MD mean (light, dashed) vs simulation without errors |
| `archive/` | Old scan_cfg-API plotting modules (no longer used) |

Simulation results (gzip files) live in `sps-simulations/momentum-acceptance/intensity_scan2/study_results/`.
All plot scripts resolve the data root via `get_path("sps_simulations_data_root")` from `config/paths.yaml`.

### New error model

`prototyping/new_model_sweeps/` — fitted error model sweeps.
Maps committed in `maps/WithErrors/`. Scripts: `generate_sweep_map.py`,
`plot_md_intensity_single_point.py`, `plot_qx_scan.py`.

### Coupling tests (octupoles / quad-shift orbit distortion)

`prototyping/coupling_tests/` — studies the effect of octupole settings and quadrupole
misalignment (orbit distortion, driving skew-quad feed-down coupling) on momentum
acceptance. Uses its own self-contained line JSON (`sps_with_aperture_inj_q20.json`, RF
cavity already configured — no `_setup_cavities()` call needed). Working point for all
death-turn data below: Qx=20.13, Qy=20.18, ξx=0.505, **ξy=0.35** (not the 0.300 default seen
elsewhere in the repo).

| Script | Purpose |
|--------|---------|
| `sps_orbit_distortion.py` | Quad-shift orbit distortion matched to a target BPM RMS, per seed |
| `rf_sweep.py` | RF-sweep tracking: ramps δ until particles are lost, records `death_turns.json` |
| `run_rf_sweep_seeds.sh` / `run_rf_sweep_octupole_sets.sh` | Batch-run `rf_sweep.py` over seeds (1, 32, 23, 47, 17, 26, 39, 40, 42, 20) × settings |
| `generate_coupling_sweep_map.py` | Aperture-limited tune map per (octupole setting, seed), reusing `rf_sweep.py`'s machine setup |
| `plot_tune_diagram_with_deaths.py` | One max-4th-order tune diagram per (setting, seed): death turns → δ → (Qx,Qy) via that seed's own map, coloured by surviving fraction, working point (WPA = Qx=20.13, Qy=20.18) marked |
| `run_coupling_maps_and_diagrams.sh` | Orchestrates the two scripts above across all settings × seeds (needs `PYTHON_BIN=<xcoll env python>`) |

Octupole settings (`default`/baseline, `flattening_nl_chroma`, `q2_zero`) are defined in
`rf_sweep.py`'s `OCTUPOLE_SETTINGS`. Tracking results live in `results_sweeps_baseline/` and
`results_sweeps_octupoles/<setting>/`. Generated maps go to `maps_tests/oct_<setting>_seed<N>/`
(gitignored — test-only, not the canonical map store); tune diagrams go to
`tune_diagrams/<setting>/seed<N>_tune_diagram.pdf` (one PDF per seed per setting).

## Map and plot storage

### Chromaticity maps (committed)

`sps-chromaticity-maps/` — canonical store, organised by model case:

```
simplified/
with_errors/
without_errors/
with_errors/quadrupole_b6/
```

Map filename convention:
```
tune_map_Qx{qx:.3f}_Qy{qy:.3f}_xix{xi_x:.3f}_xiy{xi_y:.3f}.npz
```

Plot outputs under `sps-chromaticity-maps/plots/`:
```
chroma_scan_x/   chroma_scan_y/   qx_scan/   qy_scan/   single_point_machine/
```

### Non-chromaticity maps

`SweepTrajectoryMaps/` — QxScan, QyScan, and single-point maps.

## paths.yaml keys

| Key | What it controls |
|-----|-----------------|
| `sps_simulations_data_root` | Path to `sps-simulations` GitLab clone (HTCondor results) |
| `sps_chromaticity_maps_root` | Chromaticity map store (default: `sps-chromaticity-maps/`) |
| `sweep_trajectory_maps_root` | Non-chroma sweep maps (default: `SweepTrajectoryMaps/`) |
| `line_with_ap_path` | SPS line with aperture JSON (default: `data/sps_with_aperture_inj_q20_beam_sagitta4.json`) |
| `frederik_offmom_scans_root` | `sps-offmom-scans` repo — `PlotMDIntensity.py` imports helpers from there |
| `offmom_scans_results_root` | BCT measurement JSON files (`sps-offmom-scans/results/`) |
| `legacy_workspace_root` | `~/sps_simulations` fallback (only needed if line not in `data/`) |

## SPS line

`data/` contains a committed copy of the SPS line JSON from `sps-xsuite-model`.
Update it by copying from `sps-xsuite-model` whenever the model is regenerated:
```bash
cp ~/phd/code/sps-xsuite-model/sps_with_aperture_inj_q20_beam_sagitta4.json data/
cp ~/phd/code/sps-xsuite-model/sps_q20_inj.json data/
```

## Legacy notes

Older markdown notes are archived in `markdown_legacy/` (not the current source of truth).
