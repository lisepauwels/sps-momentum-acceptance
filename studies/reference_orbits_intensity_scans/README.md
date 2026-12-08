# Reference orbits of the RF-sweep intensity scans (2025)

The reference shots of the off-momentum scans (`sps-offmom-scans/results`, reference plots of
`Analysis.ipynb`), grouped per orbit: one group is the same orbit correction on the same day; POS and
NEG shots of a group share the orbit. Purpose: fetch the closed orbit of each group (next step).

| | |
|---|---|
| `list_references.py` | builds the lists below from `sps-offmom-scans/results` (xcoll env) |
| `reference_shots.csv` | one line per kept shot: group, plane, file, cycle stamp (UTC), intensity, midpoint |
| `reference_groups.json` | per group: description, cycle stamps per plane; skipped SVD variants; discarded shots |

## Groups

All on `SPS.USER.MD2`, 3 shots (cycles) per timestamp unless noted, cycle stamps in UTC.
Intensity = injected, 1e10 p; midpoint = acceptance limit δ [1e-3] (mean over the shots).

| Group | Source | NEG shots (UTC) | POS shots (UTC) | Intensity | Midpoint NEG / POS |
|---|---|---|---|---|---|
| `20251010_no_corr` | `REF_NO_CORR` | 3, 09:25–09:27 | 3, 09:58–09:59 | 7.8 | −5.04 / 6.07 |
| `20251010_zero_corr` | `REF_ZERO_CORR` | 3, 09:34–09:35 | 3, 09:53 | 7.8 | −4.60 / 5.88 |
| `20251010_micado_corr` | `REF_MICADO_CORR` | 3, 10:10–10:11 | 3, 10:13 | 7.9 | −4.97 / 6.09 |
| `20251010_svd_corr` | `REF_SVD_CORR_1.2_0.8` | 3, 10:50 | 3, 10:48 | 7.8 | −5.04 / 6.08 |
| `20250905_reference` | `REFERENCE`, 5 Sep | 26: 10 timestamps 13:44–20:10 | – (discarded) | 8.2 (13:44: 12.2) | −5.13 / – |
| `20250929_reference` | `REFERENCE`, 29 Sep | 36: 12 timestamps 12:36–21:31 | – | 7.9 | −4.96 / – |
| `20251010_reference` | `REFERENCE`, 10 Oct | – | 12: 4 timestamps 11:39–11:52 | 15.8 | – / 6.09 |
| `20251017_reference` | `REFERENCE`, 17 Oct | – | 3: 13:29 | 8.4 | – / 5.83 |

Skipped (SVD correction at another emittance or intensity than the other corrections of 10 Oct):
`REF_SVD_CORR_2.1_0.8` (2.1 µm, 0.8e11), `REF_SVD_CORR_2.2_1.5` (2.22 µm, 1.5e11),
`REF_SVD_CORR_1.2_1.6` (1.2 µm, but 1.6e11). The kept `REF_SVD_CORR_1.2_0.8` is the one shown as "SVD
Correction" next to the other corrections in `Analysis.ipynb`.

## Retrieval and matching

`orbit_retrieval/`: the closed orbit of each group, fetched on SWAN (cells "2025 reference orbits" of
EOS `get_nxcals_data/BPMALPS_large_array_SWAN.ipynb`, cycle list `orbit_2025/cycles.csv`), copied to
`data/bpms/data` by `import_swan.py` (`--cycles FILE` for another cycle list, e.g. the 16 June 2025 one of
`../20250616_orbit_scan`), then `analyse_orbits.py`. `orbit_matching/`: see its README. Both are reused
by `../20250616_orbit_scan`.

## Notes

- **Discarded: POS of 5 Sep (all 8 shots, 18:13–18:18) and 10 Oct 12:11 (2 shots).** Too sharp a
  loss (midpoint 4.6 and 4.8e-3 instead of ~6e-3), probably an interlock; also dropped in the last cell
  of `Analysis.ipynb` (POS references with a midpoint below 5e-3). Listed in `reference_groups.json`.
- **5 Sep 13:44 NEG is at 1.2e11**, the other 5 Sep shots at 0.8e11; same midpoint.
- **10 Oct REFERENCE POS (1.6e11)** comes right after `REF_SVD_CORR_1.2_1.6` (11:34), so probably with
  the SVD correction; not recorded in the files.
- **File names are not always UTC.** Use `cycle_stamp`: the names `2025-09-05_15-44-00` and
  `2025-09-05_19-06-00` are 2 h after their cycles (13:44, 17:05 UTC).
