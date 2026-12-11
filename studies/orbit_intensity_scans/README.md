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

## Results

`results/combine_and_plot.ipynb` (run from `results/`, any env with numpy/pandas/matplotlib, e.g. `xcoll`):

1. **Combine:** the `death_turns_*.json` of all `job_*` folders of the scan on EOS
   (`~/mnt/eos/Simulations/MomentumAcceptance/orbit_intensity_scans/studies/orbit_intensity_scan/config_scan`)
   into one `results/combined/death_turns_<...>_<plane>.json.gz` per case (`at_turn` of all jobs, jobs used,
   `optics_matched`), with `combined_index.json` listing the jobs already combined. Incremental, so it can be
   re-run while the scan is running. `UPDATE = False` skips it (EOS not needed) and plots what is combined.
2. **MD:** `results/md_20250616_intensity_vs_delta.json`, the 16 June 2025 chroma scan (BCT intensity vs δ per
   shot, ξ = 0.5 / 0.7 / 1.0, DPpos / DPneg), made on SWAN by `momentum_acceptance_retrieve.ipynb` next to
   `eos-collimation/MDs/SPS_collimation_and_losses/momentum_acceptance.ipynb` (same method as that notebook).
   The debunched shots are left out; each curve starts at injection. MD midpoints: the 50 % midpoint of each shot.
3. **Plots**, with the MD on top, in `results/Figures/` (tracked as a backup):
   - `<date>_<config>/intensity_vs_delta.png`: normalised intensity vs δ, simulation solid, MD dashed,
     ξ = 0.5 / 0.7 / 1.0 in blue / green / red;
   - `<date>_<config>/{midpoints,acceptance,centre}_vs_xi.png` (helpers of `helper_functions/intensity_helpers`);
   - `midpoints.csv`: δ₅₀ DPpos / DPneg, acceptance and centre of every configuration and ξ;
   - `overview_midpoints_acceptance.png`: δ₅₀ DPpos, |δ₅₀| DPneg and acceptance of all configurations,
     grouped by date, with the MD mean ± std as bands.
   - `<date>_<config>_xi_<xi>.png` (last cell, `plot_single(config, xi, sim_label=..., title=...)`): one
     configuration at one ξ for presentations, simulation against the mean ± 1σ of the MD shots, δ₅₀ of
     each side marked, centre and acceptance written. Made for `20260526/q1__qr2` at ξ = 1.0 (quad shifts
     + medium quad rolls): δ₅₀ +6.82 / −3.75e-3 against MD +6.47 / −4.18e-3 (15–16 of 50 jobs).
     With `ref_curves=IS2_LINEAR[xi]`: the initial model (intensity_scan2, no errors) red dashed on top
     (`<date>_<config>_xi_<xi>_vs_initial.png`).
   - `<date>_<config>_xi_<xi>_vs_initial_q{x,y}.png` (`plot_single_qx(..., plane_q="x"|"y")`): the same
     curves against Q_x or Q_y instead of δ, through tune maps δ → (Q_x, Q_y): the new model and the MD with
     the map of the configuration, the initial model with its own map (`sps-chromaticity-maps`).
     `new_map="errors_only"`: the map without orbit and rolls (`..._qx_map_errors_only.png`);
     `resonances=((m, n, p), ...)`: dashed lines where each model's tune path crosses m Q_x + n Q_y = p
     (none by default).
   - `<date>_<config>_xi_<xi>_tune_diagram.png` (`plot_losses_tune_diagram`): the new model's losses in the
     tune diagram, the tune path (Q_x(δ), Q_y(δ)) of the δ scan coloured by the lost fraction.

   Tune maps: `scripts/generate_tune_map.py <date>/<config> <xi> [--no-config]` (run from
   `studies/orbit_intensity_scans/`), into `results/tune_maps/` (`.npz`, git-ignored: re-generate them).

Particles alive at the end (`at_turn == 6000`) are not counted as lost; the intensity is normalised to the
particles of the jobs combined so far. δ of the simulation: `df_to_delta(turn × |sweep_per_turn|)`.
`results/combined/` is git-ignored.
