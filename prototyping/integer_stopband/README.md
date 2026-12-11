# Tune sweep towards the integer stopband, with measured orbits

Losses when Q_x is swept from 20.13 down to the integer (20.00) in tracking, at the nominal working
point, with the May 2026 error model and the closed orbit of each measured day. Purpose: see whether,
and how, the orbit (its rms, its pattern) changes where and how much beam is lost near the integer
stopband.

## Set-up of a run

| | |
|---|---|
| Line | `sps_with_aperture_inj_q20.json`: copy of `sps-xsuite-model/orbit-model/sps_inj_q20.json` (= `data/sps_with_aperture_inj_q20.json`). The aperture line `sps_with_aperture_inj_q20_beam_sagitta4.json` with the **sagitta correction** of the dipoles (`rbend_shift = 1.1e-3` on all 744 mba/mbb, `orbit-model/preparing_line.ipynb`); apertures and doglegs included. The orbits were matched on this line. |
| RF | all cavities 200 MHz, lag 180, 0 V, except `actcse.31632` at 3 MV |
| Errors | May 2026 fitted multipoles (`install_new_model_errors`, from `prototyping/new_model_sweeps/generate_sweep_map.py`): mba b3, b5; mbb b3, b5; qf b4, b6; qd b4, b6 (`knl` overwritten) |
| Orbit | quad shifts of `orbits/<name>.json` (below) |
| Quad rolls | always: set `qr2` of `quad_rolls.json` (148 µrad rms), fitted on 19 Aug 2026 to the measured \|C⁻\| = 8.0e-3 for the shift configuration `q1` (all saved orbits are `q1`) |
| Optics | re-matched after orbit and rolls: Q = 20.13 / 20.18, ξ = 0.505 / 0.300 (`kqf0`, `kqd0`, `qph_setvalue`, `qpv_setvalue`, 6d) |
| TIDP | `tidp.11434`, Everest, CFC, 4.3 m, gap 147 mm, block movement 29 mm |
| Beam | 1000 particles, matched Gaussian, εn = 2 µm, σz = 0.224 m |
| Sweep | `qh_setvalue` from 20.13, −0.13 over 3000 turns (−4.3e-5 per turn), Q_y fixed; scattering on |

The orbit's own knobs (tune and chroma of its day) and its fitted momentum offset δ (~2–3e-4) are
**not** used: every orbit is tracked at the same working point, around δ = 0.

### The tune sweep: time-dependent knob

No turn-by-turn Python loop and no pre-matched schedule: the tune knob is an expression of the time,

```python
T = line.twiss4d().t_rev0
env["qh_setvalue"] = 20.13 + dqx_per_turn * env.ref["t_turn_s"] / T
line.enable_time_dependent_vars = True
```

With `enable_time_dependent_vars`, the tracker sets `t_turn_s = at_turn · L / (β₀c)` at the start of
every turn (`xtrack/tracker.py`, `_handle_time_dependent_vars`; = `turn · t_rev0`), and every
expression depending on it is re-evaluated. The RF sweep of xcoll (`RFSweep`) uses the same mechanism,
so both can be combined. Turn off the flag before a twiss/match; check the knobs at turn n with
`line["t_turn_s"] = n * T`.

`qh_setvalue` is the line's tune knob, **linear** in the quad strengths:
`kqf = kqf0 + (qh_setvalue − 20.13)·dkqf_h + (qv_setvalue − 20.18)·dkqf_v` (same for `kqd`;
`kqfa`, `kqda` = 9/11 of them). Checked with a 4d twiss: the tune follows the knob to a few 1e-4 over
ΔQ ≈ 0.2, but by 1–3e-3 close to Q = 20 (where the twiss tune itself becomes ill-defined). All plots
therefore use the **knob value** (`Q_x (qh_setvalue)`), not a twiss tune.

A loss in turn n has `at_turn = n`; the knob during that turn is the one set at its start,
`20.13 + dqx_per_turn · n`.

## Orbits

`orbits/<name>.json`, made by `make_orbit_files.py` from the orbit matchings (quad shifts only,
configuration `q1`: random quad shifts seed 1, 100 µm rms on top of the doglegs, then the quad shifts and
δ fitted to the measured mean orbit):

| Name | Source | Measured orbit |
|---|---|---|
| `20260526`, `20260819`, `20260824` | `sps-xsuite-model/orbit-model/output/<date>/` | MDs 2026 |
| `20251010_{no,zero,micado,svd}_corr` | `studies/reference_orbits_intensity_scans/orbit_matching/output/` | 10 Oct 2025, references with each orbit correction |
| `20250905_reference`, `20250929_reference`, `20251010_reference`, `20251017_reference` | same | 2025 reference shots of the intensity scans (mean over the shots of the day) |
| `20250616_chroma_scan` | `studies/20250616_orbit_scan/output/matching/` | **not matched yet** (orbit not fetched): skipped by `make_orbit_files.py` until it exists |

Each file: `shifts` {quad: [x, y]} in m (**totals, doglegs included: set, do not add**; 216 main quads;
the zero sextupole entries of the source are dropped), `delta`, `knobs` and `optics` of that day,
`summary` of the fit, and `measured` (the BPM orbit used in the fit, with the model at the BPMs).

The 2025 groups share one BPM exclusion list (`orbit_retrieval/output/excluded_bpms.json`, 30 channels
since the 4 reference groups were added on 8 Dec 2026); this changed the 10 Oct correction groups a bit
(\|C⁻\| without rolls 7.0 → 7.7e-3, residuals unchanged).

## Files

| | |
|---|---|
| `orbits.py` | load/apply an orbit: `load_line`, `list_orbits`, `load_orbit`, `load_quad_rolls`, `apply_orbit(line, orbit, rolls=..., knobs=...)`, `twiss_orbit`. As a script: x(s), y(s) of all orbits (`plots/orbits_xy.png`) and model vs BPMs (`plots/orbits_vs_measured.png`); `--rolls qr2`, `--delta0`, `--orbits` |
| `make_orbit_files.py` | (re)builds `orbits/*.json` and copies `quad_rolls.json` from orbit-model. Re-run after any re-matching. |
| `quad_rolls.json` | copy of `sps-xsuite-model/orbit-model/output/rolls/quad_rolls.json` (sets `qr1/2/3` per shift configuration) |
| `tune_sweep.ipynb` | the interactive version (one run, no orbit), with the loss plots at the end |
| `run_stopband_sweep.py` | the sweep for every orbit, then the plots |
| `twiss_tune_scan.py` | static twiss scan towards the integer for every orbit, beta-beating plots (below) |
| `track_tune_vs_knob.py` | the sweep of one orbit turn by turn, with a twiss at every turn: knob vs actual tune (below) |
| `stopband_width.py` | half-width g of the integer stopband 2Q_x = 40 of every orbit (below) |
| `archive_sc/` | space-charge tests, archived (below) |
| `outputs/` | results (below) |
| `plots/` | orbit plots of `orbits.py` |

```python
import orbits as O
line = O.load_line()
O.apply_orbit(line, "20260819", rolls=O.load_quad_rolls("qr2"), knobs=False)
```

## Running

Environment: `xcoll` conda env (Xsuite 0.107.9). From this directory:

```bash
python make_orbit_files.py                    # only when an orbit matching changed
python orbits.py                              # orbit overview plots
python run_stopband_sweep.py                  # no orbit + all orbits not done yet, then the plots
python run_stopband_sweep.py --orbits 20260819 20250905_reference   # some ('none' = no orbit)
python run_stopband_sweep.py --plots-only     # only the plots, from the saved files
python run_stopband_sweep.py --force          # redo runs that exist
python twiss_tune_scan.py                     # twiss scan of all runs not done yet, then the plots
python track_tune_vs_knob.py --orbit 20260819 # turn-by-turn knob vs tune of one orbit (~1 h)
python stopband_width.py                      # g of every orbit (--check: also the dQ check)
```

Other options: `--num-particles`, `--num-turns`, `--dqx` (total Q_x change), `--threads` (12).
Run time: ~19 min per run (1000 particles, 3000 turns, 12 threads; ~0.37 s per turn, the
time-dependent knob makes the tracker go turn by turn), ~4 h for all 12.

## Outputs

```
outputs/
├── death_turns_<orbit>.json        one per run (death_turns_no_orbit.json: no orbit, quad rolls only)
├── death_turns_no_orbit_notebook.json   first run of the notebook (see notes)
└── plots/
    ├── <orbit>_tune_diagram.png    lost particles at the tune knobs of their turn of loss, colour = δ at loss
    ├── <orbit>_lost_vs_qx.png      top: cumulative lost fraction vs Q_x; bottom: lost fraction per ΔQ_x = 2e-3
    ├── overview_by_name.png        cumulative lost fraction vs Q_x, all runs, legend = orbit name
    ├── overview_by_rms_x.png       same, runs sorted and coloured (plasma) by the orbit rms in x at the BPMs
    └── overview_by_rms_y.png       same, by the orbit rms in y (the notebook run, without rms, is left out)
```

`death_turns_<orbit>.json`: `at_turn`, `state` (≤ 0: lost; 1: alive) and `delta` of every particle;
the settings (`qx_start`, `qy`, `dqx_per_turn`, `num_turns`, `num_particles`, ξ, emittances, TIDP),
`twiss` after the match (Q, Q′, \|C⁻\|, `t_rev0`), the knobs, `orbit_rms_x_mm` / `orbit_rms_y_mm`
(closed orbit at the BPMs, 6d, δ = 0, with errors, rolls and match) and the run time. Survivors have
`at_turn = num_turns`: use `state` to tell them apart from a loss in the last turn.

## Twiss scan (`twiss_tune_scan.py`)

The line of a run up to the match (no TIDP, no tracking), then a 6d (and 4d) twiss at a list of knob
values `qh_setvalue` closer and closer to 20 (20.13 … 20.0005), **without re-matching**; the scan of a
run stops at the first knob value where the closed orbit or the twiss fails. Runs: `ideal` (design line:
no errors, no orbit, no rolls, matched the same way: the reference), `none` (no orbit) and every orbit.

Beta beating in every plot: (β_run(Q) − β_design(20.13)) / β_design(20.13), i.e. the machine with its
orbit at knob value Q against the design line at the nominal tune.

```
outputs_twiss_scan/
├── twiss_<tag>.npz                 all twisses of one run (git-ignored, ~3.5 MB each; keys in the docstring)
├── summary.json                    per run and knob: tunes 6d/4d, chroma, |C-|, orbit rms, rms/max beating
└── plots/
    ├── per_orbit/<tag>.png         one run: beating x, y vs s, one curve per Q (plasma)
    ├── per_orbit/all_{x,y}.png     one panel per run, sorted by orbit rms x
    ├── per_tune/qx_<Q>.png         one knob value: one curve per run (viridis = orbit rms x)
    ├── per_tune/all_{x,y}.png      one panel per knob value
    └── overview_beta_beating.png   rms and max of the beating vs Q − 20, all runs
```

Options: `--orbits`, `--qx`, `--force`, `--plots-only`.

## Knob vs actual tune, turn by turn (`track_tune_vs_knob.py`)

The 3000-turn sweep of `run_stopband_sweep.py` for one orbit, but tracked one turn at a time: at every
turn the knob of that turn is set, a 6d twiss is made (time-dependent vars and scattering off), then one
turn is tracked. Tunes are NaN where the twiss fails (near the integer).

- `outputs/turn_by_turn_<tag>.json`: per turn `knob`, `qx`, `qy`, `dqx`, `dqy`, `c_minus`, `alive`;
  plus `at_turn`, `state`, `delta` of every particle (as in `death_turns_<tag>.json`).
- `outputs/plots/<tag>_knob_vs_tune.png`: Q_x and the knob vs turn; Q_x − knob and Q_y − 20.18; lost fraction.

Options: `--orbit` (default `20260819`, `none` = no orbit), `--plots-only`, `--num-particles`,
`--num-turns`, `--dqx`, `--threads`. Done for 19 Aug 2026. Close to the integer the twiss returns the
tune with a flipped sign on a few turns; the plot uses |Q|.

## Stopband half-width (`stopband_width.py`)

g = 1/(4π) |Σ_j β_x,j ΔK_j exp(i[2μ_j − (2Q_x0 − 40)θ_j])|, θ_j = 2πs_j/C, with β, μ of the design line
(no errors, no orbit, matched) and the closed orbit x of the run's line (errors, orbit, rolls, matched),
at δ = 0. ΔK_j: every normal gradient error w.r.t. the design, x taken relative to the element's shift:

| source | ΔK L |
|---|---|
| sextupoles | k2L·x − (k2L·x)_design |
| dipole b3 | k2L·x |
| quad gradients | k1L − k1L_design (the tune match) |
| quad b4 | k3L·x²/2 |
| dipole b5 | k4L·x³/6 |

Also ΔQ_x = +1/(4π) Σ β_x ΔK L, ΔQ_y = −1/(4π) Σ β_y ΔK L (~0: every line is matched). `--check`: orbit vs
no orbit with the sextupoles only, against the twiss tune of the orbit line with the no-orbit knobs (no
re-match), including the coupling term (√(ΔQ² + |C⁻|²) − ΔQ)/2.

- `outputs/stopband_width.json`: per run `all_sources` (g, g per source, dQx, dQy) and `orbit_vs_no_orbit` (check).
- `outputs/plots/stopband_width.png`: g against the knob value of the first loss in tracking.

## Space charge (`archive_sc/`, archived)

Tests with frozen space charge (2e11 p, εn = 2 µm, σz = 0.224 m, 540 lenses, `xf.install_spacecharge_frozen`),
stopped and kept for reference: the twiss scan with space charge (`twiss_tune_scan_sc.py`,
`outputs_twiss_scan_sc/`), the tracking sweep without the TIDP (`run_stopband_sweep.py --spacecharge`
[`--sc-model quasi-frozen --sc-update N`], outputs in `archive_sc/outputs_sc*/`), the comparison with and
without space charge (`compare_spacecharge.py`) and checks of the lenses (`check_sc_lenses.py`,
`check_qf_tunes.py`). The quasi-frozen run (`outputs_sc_quasi_frozen_upd100/`, no orbit only) is not verified.

## Notes

- **First notebook run** (`death_turns_no_orbit_notebook.json`): no orbit, **no quad rolls**, and the TIDP
  set as 147 / 29 instead of 147e-3 / 29e-3 m, so its jaws were at +102 / −44 m, i.e. no TIDP. It lost
  72.6 % (all on the aperture, `state` 0), between Q_x ≈ 20.02 and 20.00. It only stored `at_turn`: losses
  are taken as `at_turn < num_turns` (a loss in the last turn is not seen). Kept for reference, plotted
  dashed and marked "[notebook]" in the overview. `death_turns_no_orbit.json` is the consistent one.
- **The notebook** (`tune_sweep.ipynb`) still has the TIDP in metres by mistake; the script has it right.
- **δ = 0.** The fitted momentum offsets of the orbits are not applied; the radial position of the beam
  is that of the matched line.
- **Tune knob vs real tune.** See above: near the integer the twiss tune differs from `qh_setvalue` by
  up to ~3e-3.
- **Quad rolls fitted for one shift configuration and one date.** `qr2` was fitted on 19 Aug 2026 with
  the q1 shifts of that day; it is applied unchanged to every orbit (the roll belongs to the magnet), so
  \|C⁻\| differs per orbit (7.2e-3 for 19 Aug after the re-match at this working point).
- **Orbit retrieval of the 2025 reference groups**: fetched on SWAN, imported with
  `orbit_retrieval/import_swan.py --eos <folder>` (a downloaded copy of EOS `get_nxcals_data/orbit_2025` works too).
  The cycle list of these four groups is `orbit_retrieval/output/cycles_references.csv`.
