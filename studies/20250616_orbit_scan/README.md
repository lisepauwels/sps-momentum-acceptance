# Closed orbit of the 16 June 2025 chroma scan, matched in Xsuite

The closed orbit of the momentum-acceptance MD of 16 June 2025 (chroma scan ξ = 0.5 / 0.7 / 1.0,
DPpos and DPneg, no bump, no tune shift: the MD curves of `../orbit_intensity_scans/results`), fitted
with quad shifts in the orbit model, once with the quad shifts only and once with the quad rolls on
top. The |C⁻| and f1001 are compared with the three 2026 dates of `sps-xsuite-model/orbit-model`.

The scripts reuse those of `../reference_orbits_intensity_scans` (fetch on SWAN, import, orbit before
the sweep, matching steps 1–4), with this MD's cycles, settings and output folders.

**Status (8 Dec 2026):** cycles and scripts ready (step 1 done); the orbit is not fetched yet (step 2,
on SWAN), so nothing is matched yet.

## Method

- **Cycles:** the 29 shots of the scan; the 6 debunched ones (second shot of each set, left out of the
  MD curves too) are not used, so 23 cycles (11 POS, 12 NEG). Cycle stamps: from the ALPS capture headers
  of `sps_simulations/MD_data/20250616/bpm`. `SPS.USER.MD2`.
- **Orbit:** `BPMALPS_<i>/Orbit`, 1 ms sampling. RF-sweep start detected per cycle, as in
  `analyse_orbits.py`. The radial steering starts ~500 ms after injection here (1000 ms in the autumn
  MDs), so the orbit window is ~300–470 ms after injection (`WINDOW_START_MS = 300` instead of 400).
  One mean orbit over all cycles, NEG and POS together, all ξ.
- **Matching:** as `reference_orbits_intensity_scans/orbit_matching`. Random quad shifts (seed 1, 100 µm
  rms) on top of the doglegs, then quad shifts and δ fitted. Tune and chroma re-matched at every
  iteration, at 20.13 / 20.18 and ξ = 0.5 / 0.5.
- **Configurations:** `q1__none` (quad shifts only) and `q1__qr2`: the medium quad-roll set fitted on
  19 Aug 2026 to |C⁻| = 8.0e-3, applied unchanged.
- **BPMs:** `data/bpms/data/20250616/bad_bpms.json` is the 2025 list (BPH.62008/63008 faulty,
  BPH.63608 offset), plus the channels sigma-clipped in any cycle.

## Running

1. `python make_cycles.py` (`xcoll`): writes `shots.csv`, the timestamp table in
   `data/bpms/data/20250616/chroma_scan/` and `output/cycles_20250616.csv`. Already done.
2. **On SWAN:** put `output/cycles_20250616.csv` in `get_nxcals_data/orbit_2025/` on EOS. In
   `BPMALPS_large_array_SWAN.ipynb`, run the cells of "2025 reference orbits" up to the definition of
   `run_orbits`, then:
   ```python
   ORBIT_CYCLES = pd.read_csv(ORBIT_OUT / "cycles_20250616.csv", dtype=str)
   run_orbits(limit=1)     # test: 6 crates with data, beam_present=True
   run_orbits()
   ```
3. **Import**, with EOS mounted:
   `python ../reference_orbits_intensity_scans/orbit_retrieval/import_swan.py --cycles cycles_20250616.csv`
4. `python analyse_orbit.py`: orbit before the sweep, in `output/retrieval/`. Check in
   `output/retrieval/plots/20250616_chroma_scan/` that the window is after the injection transient.
5. In `matching/`:
   ```bash
   python step1_match_orbit.py
   python step2_build_configs.py
   python step3_analyse.py
   python step4_plots.py
   python step5_compare_2026.py
   ```

## Files

| | |
|---|---|
| `make_cycles.py`, `shots.csv` | the shots: plane, ξ, cycle stamp, debunched, midpoint |
| `analyse_orbit.py` | `analyse_orbits.py` of the reference orbits, on this group |
| `matching/common.py` | settings of the matching (group, optics, roll set, paths) |
| `matching/step1-4_*.py` | wrappers that run the steps of `reference_orbits_intensity_scans/orbit_matching` |
| `matching/step5_compare_2026.py` | comparison with the 2026 dates |
| `output/retrieval/` | `group_mean_orbits.csv`, `rf_sweep_start.csv`, `excluded_bpms.json`, `stats.csv`, plots |
| `output/matching/20250616_chroma_scan/` | `shift_configs.json`, `orbit_fit.csv`, `configs.json`, `analysis.csv`, `f1001.npz`, plots |
| `output/matching/plots/` | `c_minus_groups.png`: \|C⁻\| with the 2026 dates and the measured 19 Aug value. `orbits_vs_2026.png`: measured orbits. `f1001_vs_2026.png`: \|f1001\| per date, no roll and qr2. Also `shifts_comparison.png`. |
| `output/matching/cminus_vs_2026.csv` | \|C⁻\|, model orbit rms and fit residual per date and configuration |
