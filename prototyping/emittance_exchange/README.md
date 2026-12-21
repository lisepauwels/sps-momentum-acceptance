# Emittance exchange: random sextupole rolls

Question: can skew sextupoles (from sextupole rolls) produce the tune/emittance exchange seen near 2Qx − Qy in the BBQ data
of 16 June 2025? This is a hypothesis, not a confirmed mechanism.

All 50 sets with more particles, on HTCondor: `studies/emittance_exchange/`.

| file | |
|---|---|
| `theory.md` | hypothesis, formulas, OMC lines, how to see the exchange, sources |
| `01_sext_rolls.ipynb` | 50 sets of random rolls of the 108 `lsf`/`lsd` (Gaussian, 100 µrad rms), ranking by 2Qx − Qy |
| `sext_rolls.json` | output of 1: `ranking` (strongest first) and the sets `sr1`...`sr50`, unscaled, in rad |
| `ranking.png` | output of 1: 2Qx − Qy driving term \|h2001\| of every set, relative to the median set |
| `02_rf_sweep.ipynb` | one set (default: the strongest) × `SCALE`, RF sweep with a turn-by-turn monitor, start of the post-analysis |
| `outputs/` | output of 2: monitor data, `<set>_x<SCALE>_<plane>.npz` (not in git) |
| `formula_test/` | test of the ranking formula with single-particle tracking (script, results, plots) |
| `roll_comparison/` | 3 strongest and 3 weakest sets, ×1 and ×100: spectra of single particles, no sweep |
| `rf_sweep/` | RF sweeps of `sr41` with 100 particles, other tunes, ξ and sweep speeds; comparison with the BBQ (own README) |
| `archive/` | first version (script + one notebook) |

Machine in both notebooks: orbit-model2 line of 26 May 2026 (orbit, quad rolls `qr3`) + May 2026 errors, 20.13 / 20.18,
ξ = 1.0 / 1.0.

## Later

- Move the spectral functions (`fft_waterfall`, `closest_cluster_dbscan_1d`) to `helper_functions/spectral_helpers/` and
  import them from there in both `bbq_framework` (now in `bbq_core.py`) and the simulation, so that measured and simulated
  data get the same analysis. For now `02_rf_sweep.ipynb` has its own copy of the waterfall.
- `bbq_core.fft_waterfall` takes an `Acquisition` (window step in ms); the helper should take a plain signal and a step in turns.
- After that, check that `bbq_framework` and `rf_sweep/rf_sweep_tunes.py` still run.

## Ranking of the roll sets: derivation

**Status: agrees with tracking** (`formula_test/`), not compared with MAD-NG. Derived by hand from standard first-order
resonance theory (Guignard's driving terms; closely related to the RDT f2001), not taken from a specific paper or from xsuite.

### 1. A rolled sextupole has a skew part

Potential of a normal sextupole:

    V = (k2L/6) (x³ − 3xy²)

Small roll θ: x → x + θy, y → y − θx. Keeping the terms linear in θ:

    x³    → x³ + 3θ x²y
    −3xy² → −3xy² − 3θ y³ + 6θ x²y

    ΔV = (k2L/6) (9θ x²y − 3θ y³) = (k2L/6) 3θ (3x²y − y³)

This is a skew sextupole of strength 3θ k2L. The sign depends on the roll convention; it is the same for all sextupoles, so
it does not change the ranking.

### 2. Which resonances x²y and y³ drive

Betatron motion, with φ advancing by 2πQ every turn:

    x = √(2Jx βx) cos φx        y = √(2Jy βy) cos φy

    x²y ∝ cos²φx cos φy = ½ cos φy + ¼ cos(2φx + φy) + ¼ cos(2φx − φy)
    y³  ∝ cos³φy        = ¾ cos φy + ¼ cos(3φy)

The phase of cos(2φx − φy) moves by 2π(2Qx − Qy) per turn. If 2Qx − Qy is not an integer, the term changes sign from turn to
turn and averages out. If it is an integer, it is the same every turn and the kicks add up: this is the resonance.

| term | resonance | at 20.13 / 20.18 |
|---|---|---|
| cos(2φx − φy), from x²y | 2Qx − Qy = 20 | 20.08: close |
| cos(2φx + φy), from x²y | 2Qx + Qy = 60 or 61 | 60.44: far |
| cos(3φy), from y³ | 3Qy = 61 | 60.54: far, reached at Qy = 20.333 |

**Where a resonance is seen in the spectrum (reference: OMC).** Rule from `omc3/optics_measurements/rdt.py` (0.29.0), which
refers to eqs. 3.27 and 3.28 of [A. Franchi's thesis](https://repository.gsi.de/record/55413/files/GSI-Diss-2006-07.pdf).
An RDT f_jklm belongs to the resonance (j−k) Qx + (l−m) Qy and is seen at

    x spectrum (j ≠ 0):  (1−j+k) Qx + (m−l) Qy
    y spectrum (l ≠ 0):  (k−j) Qx + (1−l+m) Qy

| resonance | RDT | line in x | line in y |
|---|---|---|---|
| 2Qx − Qy | f2001 (x) / f0210 (y) | (−1, 1) = Qy − Qx | (2, 0) = 2Qx |
| 3Qy | f0030 | – | (0, −2) = −2Qy |
| Qx − Qy (coupling) | f1001 (x) / f0110 (y) | (0, 1) = Qy | (1, 0) = Qx |

(a, b) is the OMC notation for the line a Qx + b Qy. The main lines are (1, 0) in x and (0, 1) in y. The line at 2Qx − Qy
itself, (2, −1), does not belong to the 2Qx − Qy RDT.

### 3. Sum over the sextupoles

At sextupole j, x²y ∝ βx √βy and the phase of the 2Qx − Qy term is 2μx − μy. Each sextupole is a vector with that length and
direction, and the vectors are added:

    h2001 = Σj 3 θj (k2L)j βx,j √βy,j exp(i [2μx,j − μy,j − 2πΔ sj/C]),    Δ = 2Qx − Qy − 20

(μ in rad.) The term 2πΔ s/C removes the small distance to the resonance, so that the phase closes after one turn.
Constant factors are left out: only the ratio between the sets matters.

- Two equal kicks with the same phase: total 2. Half a turn apart: total 0. So a small |h2001| = the rolls mostly cancel.
- h2001 is linear in θ: multiplying the rolls by `SCALE` multiplies |h2001| by `SCALE`, and the ranking stays the same.

β, μ, s and the tunes come from the xsuite twiss (matched machine, without sextupole rolls), k2L from the line, θ from
`sext_rolls.json`.

### Not in h2001

- Effects of second order in the strengths, e.g. linear coupling combined with the normal sextupoles.
- Other sources of skew sextupole field, e.g. the vertical orbit in the b4 errors of the quadrupoles.
- The change of optics with δ during the RF sweep (h2001 is at δ = 0).

The first two are present without any sextupole roll: compare with `SCALE = 0`.
