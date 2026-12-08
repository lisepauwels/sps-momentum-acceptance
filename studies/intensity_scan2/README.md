# IntensityScan2: chromaticity scan, simulation vs the 16 June 2025 MD

Chromaticity scan of the momentum acceptance (RF sweep) of the SPS at injection, simulated with the
model without errors (`linear`) and with errors (`errors`), compared with the 16 June 2025 MD.

## Data

- **Simulation:** `combined_<linear|errors>_<xi>.json.gzip` in
  `sps-simulations/momentum-acceptance/intensity_scan2/study_results/` (path from `sps_simulations_data_root`
  in `config/paths.yaml`), xi from −1.5 to 1.5. Intensity = 1 − cumulative losses / (2000 × 500 particles),
  δ from the turn with `df_to_delta` (1 Hz/turn).
- **MD midpoints:** `data/midpoints_MD.json`, δ₅₀ per shot, 16 June 2025 (no bump, no tune shift).
- **MD curves:** `../orbit_intensity_scans/results/md_20250616_intensity_vs_delta.json`, BCT intensity vs δ
  per shot (made on SWAN by `momentum_acceptance_retrieve.ipynb`, next to
  `eos-collimation/MDs/SPS_collimation_and_losses/momentum_acceptance.ipynb`; the debunched shots flagged).

## Scripts

| | |
|---|---|
| `generate_figures.py` | main entry point: all figures of the study in `Figures/` (`load_study_results` is the loader of the simulations) |
| `figures.ipynb` | interactive version of `generate_figures.py` |
| `generate_intensityscan2_missing_without_errors_maps.py` | sweep maps for the chroma points of the study |
| `plot_presentation_md_vs_no_errors.py` | two presentation figures, same size, axes and legend positions, to show one after the other (below) |
| `archive/` | old plotting modules (no longer used) |

## Presentation figures

`python plot_presentation_md_vs_no_errors.py` (`xcoll` env) → `Figures/presentation/`:

- `md_mean.png`: MD only, ξ = 0.5 / 0.7 / 1.0 (blue / green / red), mean of the non-debunched shots
  (3–4 per side) on a common |δ| grid from 0.2e-3 (drops the injection dip at δ = 0), ± 1σ band.
- `md_mean_vs_no_errors.png`: the same MD means light and dashed, the simulation without errors solid on
  top. Without errors the DPneg edge is 1.5–2e-3 further out than the MD at every ξ; DPpos is close.
