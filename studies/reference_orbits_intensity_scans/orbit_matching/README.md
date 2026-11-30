# Orbit matching of the 2025 reference orbits

Each mean orbit of `../orbit_retrieval` (one per reference group, mean of its cycles before the RF
sweep) is reproduced in Xsuite with quad shifts, as for the 2026 MDs in
`sps-xsuite-model/orbit-model` (whose `model.py` is imported, not copied). Then the same coupling
analysis, without and with quad rolls.

## Method

- **Shifts:** quads only, as `q1` of orbit-model. Random quad shifts (seed 1, 100 µm rms) on top of the
  doglegs, then the quad shifts and the momentum offset δ are fitted to the measured orbit. Tune and
  chroma are re-matched at every iteration. The sextupoles are not shifted.
- **Optics:** 20.13 / 20.18, ξ = 0.5 / 0.5 for every group. This is the nominal working point of
  the 2025 scans, not measured per group; change it in `common.py` if a group was at another setting.
- **Rolls:** the medium quad-roll set of orbit-model, `q1/qr2` (148 µrad rms), fitted on 19 Aug 2026
  to the measured |C⁻| = 8.0 ± 0.32e-3. It is applied unchanged (the roll belongs to the magnet), and
  nothing is re-matched after it.
- **Configurations:** per group, `q1__none` and `q1__qr2` in `output/<group>/configs.json`, with the
  same format as orbit-model (`model.apply_config`).

## Running

Environment: the `xcoll` conda env. Run from this directory, after `../orbit_retrieval/analyse_orbits.py`:

```bash
python step1_match_orbit.py      # copies the group means to output/measured_orbits.csv, fits (~2 min per group)
python step2_build_configs.py
python step3_analyse.py          # --cta: also |C-| from a closest tune approach scan
python step4_plots.py            # --no-2026: without the orbit-model dates
```

All steps take `--groups`; by default every group with a measured orbit. If a new group is fetched,
re-run `analyse_orbits.py` first. The common BPM exclusion can change, so re-run all groups.

## Files

| | |
|---|---|
| `common.py` | groups (label, tunes, chroma), shift configuration, roll set, paths |
| `output/measured_orbits.csv` | the group mean orbits (copy of `group_mean_orbits.csv`, `date` = group) |
| `output/<group>/` | `shift_configs.json`, `orbit_fit.csv`, `orbit_summary.csv` (step 1); `configs.json` (step 2); `analysis.csv`, `f1001.npz`, `model_orbits.csv` (step 3) |
| `output/<group>/plots/` | `orbit_and_shifts.png`, `orbit_residual.png`, `f1001.png` |
| `output/plots/` | `c_minus_groups.png` (\|C⁻\| per group, with the 2026 dates and the measured value; and against the rms vertical orbit), `shifts_comparison.png`, `f1001_comparison.png` |
