# Test of the 2Qx − Qy driving term formula

Is the formula used to rank the sextupole roll sets (`../README.md`) right? The same quantity is obtained in two independent
ways: **the size of the line at 2Qx in the vertical motion caused by the sextupole rolls [µm]**.

**Tracked** (`track.py`, `analyse.py`)

1. One particle, x = 3 σ (about 8.4 mm), y = 0, δ = 0, RF off, 6000 turns; x and y saved every turn at the start of the line.
2. Qx = frequency of the largest line in x. Amplitude and phase of y at 2Qx (Hann window), phase taken relative to x.
3. The same without sextupole rolls is subtracted (as complex numbers): `y_at_2Qx_change_um`.

**Formula** (`formula()` in `track.py`), no tracking

1. Vertical kick of each rolled sextupole: 3θ k2L x²/2 (up to sign). x² contains 2Qx with amplitude Jx βx.
2. Sum over the 108 sextupoles with their phases 2μx − μy (this is h2001) and 2μx + μy.
3. Sum over all previous turns: factor 1/(1 − exp(−2πi(2Qx ∓ Qy))), large close to the resonance.

The formula uses the twiss of the line without sextupole rolls, and the Jx measured in the tracking.

As an equation (μ and Q in units of 2π, j = sextupole, 0 = start of the line; derivation of the kick in `../README.md`):

    Kj = (3/2) θj (k2L)j Jx βx,j √(βy,j βy,0)

    S∓ = Σj Kj exp(2πi [2μx,j ∓ μy,j])
    r∓ = exp(−2πi [2Qx ∓ Qy])

    amplitude of y at 2Qx = ½ | S− r−/(1 − r−)  −  S+ r+/(1 − r+) |

The first term is 2Qx − Qy, the second 2Qx + Qy. r/(1 − r) is the sum over all previous turns. |S−| is |h2001| up to a
constant factor and the small phase 2πΔ s/C used in the ranking.

## Cases

| line | content |
|---|---|
| `simple` = bare machine | `sps_inj_q20.json`: no measured orbit, quad rolls or magnet errors. **It still has the vertical dogleg at 518** (see below) |
| `real` = May 2026 machine | orbit + quad rolls `qr3` of 26 May 2026 + May 2026 errors |

Every machine is tracked without sextupole rolls (reference) and with each roll set.

Each at Qx = 20.13 (2Qx − Qy = 20.08) and 20.10 (20.02), Qy = 20.18, ξ = 1.0 / 1.0. Roll sets: `sr41` ×1, ×10, ×100;
`sr30`, `sr27`, `sr4`, `sr17` ×10 (from strong to weak).

## Running (about 2 min)

```bash
for k in simple real; do for q in 20.13 20.10; do python track.py $k $q 3 & done; done; wait    # 4 x 3 processes
python analyse.py
```

| output | |
|---|---|
| `data/` | turn-by-turn x, y and the formula (not in git: `*.npz`) |
| `results.csv` | all numbers |
| `plots/tracking_vs_formula.png` | one point per roll set and scale; on the dashed line both agree |
| `plots/spectra.png` | spectrum of y without sextupole rolls and with `sr41` ×100 |
| `plots/spectra_xy_marked.png` | spectra of x and y at Qx = 20.13 up to 0.5, with Qx, Qy, 2Qx, 2Qx − Qy, Qy − Qx and 3Qy marked |
| `SETTINGS.md` | settings of the tracking |

## Results

- **Bare machine:** tracking and formula agree within 3 % (up to 9 % for `sr17`, where the rolls nearly cancel).
- **May 2026 machine:** the change caused by the rolls agrees within 5 % (`sr4` 10 %, `sr17` 15-35 %).
- In the May 2026 machine there is already a 2Qx line in y without sextupole rolls: 22 µm (Qx = 20.13) and 70 µm (20.10). `sr41` ×1
  adds 0.08 / 0.36 µm, ×100 adds 7.8 / 35 µm.
- The line at Qx in y is 576 / 365 µm in the May 2026 machine and changes by less than 1 % with the sextupole rolls.

Tracked (change of the 2Qx line in y caused by the rolls) against formula, from `results.csv`:

| machine | Qx | set | tracked [µm] | formula [µm] | difference |
|---|---|---|---|---|---|
| bare | 20.13 | sr41 ×1 | 0.0806 | 0.0802 | +0.5 % |
| bare | 20.13 | sr41 ×10 | 0.806 | 0.802 | +0.4 % |
| bare | 20.13 | sr41 ×100 | 8.05 | 8.02 | +0.4 % |
| bare | 20.13 | sr30 ×10 | 0.848 | 0.847 | +0.2 % |
| bare | 20.13 | sr27 ×10 | 0.378 | 0.38 | -0.4 % |
| bare | 20.13 | sr4 ×10 | 0.122 | 0.119 | +2.5 % |
| bare | 20.13 | sr17 ×10 | 0.0432 | 0.0403 | +7.2 % |
| bare | 20.10 | sr41 ×1 | 0.364 | 0.371 | -1.9 % |
| bare | 20.10 | sr41 ×10 | 3.64 | 3.71 | -1.9 % |
| bare | 20.10 | sr41 ×100 | 36.4 | 37.1 | -2.0 % |
| bare | 20.10 | sr30 ×10 | 3.13 | 3.19 | -1.7 % |
| bare | 20.10 | sr27 ×10 | 1.5 | 1.53 | -2.2 % |
| bare | 20.10 | sr4 ×10 | 0.402 | 0.398 | +1.2 % |
| bare | 20.10 | sr17 ×10 | 0.052 | 0.0569 | -8.6 % |
| May 2026 | 20.13 | sr41 ×1 | 0.0786 | 0.0786 | +0.0 % |
| May 2026 | 20.13 | sr41 ×10 | 0.785 | 0.786 | -0.1 % |
| May 2026 | 20.13 | sr41 ×100 | 7.77 | 7.85 | -1.1 % |
| May 2026 | 20.13 | sr30 ×10 | 0.827 | 0.819 | +1.0 % |
| May 2026 | 20.13 | sr27 ×10 | 0.373 | 0.365 | +2.3 % |
| May 2026 | 20.13 | sr4 ×10 | 0.114 | 0.117 | -2.2 % |
| May 2026 | 20.13 | sr17 ×10 | 0.0571 | 0.0497 | +14.9 % |
| May 2026 | 20.10 | sr41 ×1 | 0.365 | 0.371 | -1.6 % |
| May 2026 | 20.10 | sr41 ×10 | 3.64 | 3.71 | -1.9 % |
| May 2026 | 20.10 | sr41 ×100 | 35.5 | 37.1 | -4.3 % |
| May 2026 | 20.10 | sr30 ×10 | 3.21 | 3.14 | +2.2 % |
| May 2026 | 20.10 | sr27 ×10 | 1.47 | 1.48 | -0.5 % |
| May 2026 | 20.10 | sr4 ×10 | 0.363 | 0.401 | -9.6 % |
| May 2026 | 20.10 | sr17 ×10 | 0.15 | 0.111 | +34.6 % |

Dogleg in the bare machine: `qd.51710`, `qfa.51810`, `qd.51910` are shifted vertically, with vertical correctors. A vertical
orbit up to 0.35 mm remains in the sextupoles, so |C⁻| = 1e-4 and y is not exactly zero without sextupole rolls. Checked at
Qx = 20.13 (2000 turns) with the dogleg removed:

| bare machine, amplitude in y | Qx | 2Qx |
|---|---|---|
| with dogleg, without sextupole rolls | 3.5 µm | 0.11 µm |
| without dogleg, without sextupole rolls | 0 (1e-14) | 0 (1e-14) |
| without dogleg, with `sr41` ×100 | 0.08 µm | 8.0 µm |

Pitfall: a first version measured Qx in steps of 2.5e-6. Over 6000 turns that error rotates the phase enough to leave 1-5 µm
after the subtraction in the May 2026 machine. The fine steps in `tune()` are needed.

Limits: one particle, one amplitude, fixed tunes, δ = 0. This tests the formula, not the emittance exchange during an RF sweep.
