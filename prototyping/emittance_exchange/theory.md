# Theory: emittance exchange, 2Qx − Qy and sextupole rolls

Each section says where it comes from: **[OMC]** checked in the `omc3` code, **[tracking]** checked with our own tracking,
**[derived]** standard theory written out by hand, not yet checked against a source or tracking.

## 1. Hypothesis (Lise)

1. During the RF sweep the beam crosses 2Qx − Qy = 20. This exchanges emittance between x and y.
2. After that, the BBQ shows the lines of the strong linear coupling, which move together with Qx and Qy.

So the BBQ waterfall does not show the exchange itself; the simulation has to (section 7).

Open point: the BBQ sees the beam centre, not the beam size. A larger εy does not by itself make the Qx line in the vertical
BBQ signal stronger. To be checked with the simulated centroid.

## 2. A rolled sextupole has a skew part [derived; size confirmed by tracking]

Normal sextupole:

    V = (k2L/6) (x³ − 3xy²)

Small roll θ (x → x + θy, y → y − θx), linear in θ:

    ΔV = (k2L/6) · 3θ · (3x²y − y³)

This is a skew sextupole of strength 3θ k2L (up to the sign convention of the roll). 100 µrad gives 0.03 % of k2, 10 mrad 3 %.

Vertical kick for a particle with y = 0:

| magnet | vertical kick | at y = 0 |
|---|---|---|
| normal quadrupole | ∝ y | 0 |
| normal sextupole | ∝ xy | 0 |
| rolled sextupole | ∝ 3θ k2L x²/2 | **not 0** |

So a rolled sextupole drives y without any orbit or coupling. A normal sextupole needs y ≠ 0, a vertical closed orbit (which
makes it a skew quadrupole: linear coupling), or existing coupling.

## 3. Which resonances [derived]

    x²y ∝ cos²φx cos φy = ½ cos φy + ¼ cos(2φx + φy) + ¼ cos(2φx − φy)
    y³  ∝ cos³φy        = ¾ cos φy + ¼ cos(3φy)

A term adds up from turn to turn when its phase advances by an integer per turn:

| term | resonance | at 20.13 / 20.18 |
|---|---|---|
| x²y | 2Qx − Qy = 20 | 20.08, close |
| x²y | 2Qx + Qy | 60.44, far |
| y³ | 3Qy = 61 | 60.54, reached at Qy = 20.333 |

Crossings during the sweep, with ξ = 1 in both planes and linear chromaticity only (the non-linear part shifts them):

| condition | δ | sweep |
|---|---|---|
| 2Qx − Qy = 20 | −4.0e-3 (Qx ≈ 20.05, Qy ≈ 20.10) | `DPneg` |
| Qx = 20 | −6.5e-3 | `DPneg` |
| 3Qy = 61 | +7.6e-3 | `DPpos`, just before the end (8.4e-3) |

## 4. Driving term h2001 and the ranking [derived; confirmed by tracking]

    h2001 = Σj 3 θj (k2L)j βx,j √βy,j exp(i [2μx,j − μy,j − 2πΔ sj/C]),    Δ = 2Qx − Qy − 20

(constant factors left out). Every sextupole is a vector with length ∝ θ k2L βx √βy and direction 2μx − μy. If the vectors line
up, |h2001| is large; if they point in all directions, they cancel. It is first order in the sextupole strength, so the linear
twiss is enough. The form is that of Guignard's driving terms.

Not included: effects of second order in the strengths (e.g. coupling combined with the normal sextupoles), the orbit in the b4
errors, and the change of the optics with δ.

The size of the resulting line in y (formula in `formula_test/README.md`) agrees with tracking within 5 % for the strong and
middle sets; the weak sets differ by up to 10 % (`sr4`) and 35 % (`sr17`), because their rolls nearly cancel.

## 5. Where a resonance is seen in the spectrum [OMC]

**OMC is the reference.** Source: `omc3/optics_measurements/rdt.py` (0.29.0), docstring of `_generate_plane_rdts` and function
`_determine_line`, which refer to eqs. 3.27 and 3.28 of A. Franchi's thesis. f_jklm belongs to (j−k) Qx + (l−m) Qy:

    x spectrum (j ≠ 0):  (1−j+k) Qx + (m−l) Qy
    y spectrum (l ≠ 0):  (k−j) Qx + (1−l+m) Qy

| resonance | RDT | line in x | line in y |
|---|---|---|---|
| main lines | | (1, 0) = Qx | (0, 1) = Qy |
| 2Qx − Qy | f2001 (x) / f0210 (y) | (−1, 1) = Qy − Qx | (2, 0) = 2Qx |
| 3Qy | f0030 | – | (0, −2) = −2Qy |
| Qx − Qy (coupling) | f1001 (x) / f0110 (y) | (0, 1) = Qy | (1, 0) = Qx |

(a, b) = a Qx + b Qy, the OMC notation.

- **2Qx − Qy is a condition, not the frequency of a line.** The rolled sextupole pushes y with x², so at 2Qx. The response is large
  when 2Qx is close to Qy (fractional): then (2, 0) falls on Qy, and (−1, 1) falls on Qx.
- The line at 2Qx − Qy itself, (2, −1), does not belong to this RDT.
- With x only, a tune q cannot be told from 1 − q (folding). With x − i px (normalised) the full range 0-1 is available.
- There is a spectrum in x without errors or sweep, as soon as the particle does not start on the closed orbit.

## 6. BBQ waterfall [positions: OMC; the rest: derived]

| line | moves | meaning |
|---|---|---|
| (1, 0) in V, (0, 1) in H | with Qx, with Qy | linear coupling |
| (2, 0) in V | twice as fast as Qx, meets Qy | 2Qx − Qy |
| (−1, 1) in H | almost flat at about 0.05, Qx comes down to it | 2Qx − Qy |

- The coupling line is proportional to the oscillation amplitude, the (2, 0) line to its square. For the small oscillation of the
  beam centre, the coupling line therefore dominates.
- Near Qx = Qy, coupling mixes the planes fully: both tunes in both planes.

**Window length.** During a sweep the tune moves within the FFT window. Our sweep: 0.5 Hz/turn (3000 Hz in 6000 turns, about 0.14 s),
Δδ = 1.4e-6 per turn, ΔQ = 2.8e-5 per turn at ξ = 1.

| window [turns] | tune moves | resolution 1/N |
|---|---|---|
| 1024 | 0.029 | 0.001 |
| 256 | 0.007 | 0.004 |

Best when both are equal: N ≈ 1/√(2.8e-5) ≈ 190 turns. A 4 times slower sweep allows a 2 times longer window.

**Compared with the MD of 16 June 2025** (radial steering 0 to 32 mm in 2484 ms, `bpm_framework/config/md_20250616.py`):

| | MD | simulation |
|---|---|---|
| sweep speed | 0.031 Hz/turn | 0.5 Hz/turn, 16 times faster |
| Δδ per turn | 8.7e-8 | 1.4e-6 |
| FFT window | 2048 turns | 400 turns (`rf_sweep/bbq_comparison.py`) |
| tune moves in a window (ξ = 1) | 0.0036 | 0.011 |

We keep the fast sweep (that is the point of a simulation) and adapt the window. A window of 2048 turns would smear the simulated
tune over 0.057; 256 turns or less blurs the synchrotron sidebands together. The measured H lines at ξx = 1 also come in parallel, about Qs ≈ 0.012 apart (synchrotron sidebands).

## 7. How to see the emittance exchange in simulation [derived; slope −½ seen in tracking, section 9]

Action J of a particle: x = √(2Jx βx) cos φx. Emittance = average of J over the beam.

**What each resonance conserves.** Close to one resonance only its slow term matters:

    H ∝ Jx √Jy cos(2φx − φy)         (2Qx − Qy)
    H ∝ √(Jx Jy) cos(φx − φy)        (coupling)

With dJ/dt = −∂H/∂φ, the derivative brings down the factor in front of φx and φy:

    2Qx − Qy:   dJx : dJy = 2 : −1     →  Jx + 2Jy constant
    coupling:   dJx : dJy = 1 : −1     →  Jx + Jy constant

| resonance | constant | slope of ΔJy against ΔJx | if εx decreases by 1 |
|---|---|---|---|
| 2Qx − Qy | Jx + 2Jy | −½ | εy increases by ½ |
| coupling | Jx + Jy | −1 | εy increases by 1 |

Both work in either direction (x to y or y to x). The slope tells which resonance does the exchange.

**From x, px, y, py to J**

1. Subtract the closed orbit at the δ of the particle (dispersion). It moves during the sweep and would look like growth.
2. Normalise with the optics at that δ:

       X = x/√βx,   P = (αx x + βx px)/√βx,   Jx = (X² + P²)/2

3. Use the coupled normal modes instead of plain x and y. Otherwise linear coupling alone makes Jx and Jy go up and down.
4. Only use the particles that survive to the end: losses also lower the emittance.

**Plots**

1. εx and εy against δ, with the 2Qx − Qy crossing marked.
2. εx + 2εy and εx + εy against δ: the flat one is the resonance responsible.
3. ΔJy against ΔJx, one point per particle, with slopes −½ and −1.
4. Normalised phase space (X, P) in x and y before, during and after the crossing.

`02_rf_sweep.ipynb` saves what is needed: x, px, y, py, ζ, δ of every particle and turn.

## 8. How an RDT is measured, and what that has to do with the exchange [line: OMC; amplitude formula: derived]

1. Kick the whole bunch (kicker or AC dipole). All particles then move together, and the beam centre behaves almost like one particle
   with a large amplitude.
2. Record all BPMs turn by turn, at fixed tunes and fixed δ (no sweep).
3. Get px from pairs of BPMs with known phase advance and β.
4. FFT. The main line gives the action of the beam centre: amplitude √(2Jx βx).
5. The small lines give the RDT. For 2Qx − Qy, in x:

       A(−1, 1) / A(1, 0) = 4 |f2001| √(2Jy)

The line grows with the amplitude, f2001 does not. So the action is needed; in practice one kicks at several strengths and fits the
line against the action.

| | RDT measurement | our sweep |
|---|---|---|
| question | how strongly is 2Qx − Qy driven? | what does crossing it do to the beam? |
| tunes | fixed, away from the resonance | swept through it |
| beam | kicked, moves together | not kicked, random phases |
| action | one, of the beam centre | one per particle; their mean is the emittance |

Link: f2001 is the driving term divided by the distance to the resonance. At the same tunes, a larger f2001 means a stronger resonance
and more exchange at the same crossing speed. The BBQ gives no calibrated RDT: one location, no px, unknown amplitude.

**Action and emittance.** J belongs to one particle: circle of radius √(2J) in normalised phase space. εx = mean of Jx over the beam. On
2Qx − Qy some particles gain Jx and others lose it, so the emittance can stay almost flat while single particles do exchange.

## 9. What the tracking showed so far [tracking]

Single particles, fixed tunes, δ = 0, no sweep. May 2026 machine, Qx = 20.13, start at 3σ in x and y (`roll_comparison/`):

| | (−1, 1) in x | (2, 0) in y | (1, 0) in y, coupling |
|---|---|---|---|
| without sextupole rolls | 71 µm | 22.8 µm | 553 µm |
| rolls ×1 (100 µrad rms), all 6 sets | change ≤ 0.5 % | ≤ 0.5 % | < 0.1 % |
| ×100, 3 strongest sets | 21-43 % | 26-32 % | < 2 % |
| ×100, 3 weakest sets | ≤ 7 % | ≤ 6 % | < 1 % |

- The machine already has both 2Qx − Qy lines without sextupole rolls. Possible sources: coupling combined with the normal
  sextupoles, and the vertical orbit in the b4 errors (not separated).
- Rolls of realistic size do not change the lines visibly.

RF sweep with 100 particles, `sr41`, `DPneg` (`rf_sweep/`):

| ξx / ξy | 2Qx − Qy = 20 at δ | first loss at δ (×1 / ×100) | exchange |
|---|---|---|---|
| 1.0 / 1.0 | −4.75e-3 | −1.73e-3 / −1.90e-3 | cannot be tested, beam lost first |
| 1.0 / 0.35 | −2.4e-3 | −2.88e-3 / −2.78e-3 | yes, per particle; slope ΔJy/ΔJx −0.26 (−0.42 to −0.13) / −0.41 (−0.49 to −0.30) |

- Many particles lie on the slope −½ of 2Qx − Qy, not on the −1 of coupling. In some, Jx changes and Jy hardly does (not understood).
- ×1 and ×100 change the same particles by similar amounts (correlation 0.89): large rolls are not needed for the exchange.

Tunes and ξ of the MD (20.133 / 20.204, 0.93 / 0.23), `sr41` ×1, 100 particles; 2Qx − Qy = 20 at δ = −1.77e-3 in the model:

- **Negative δ:** the changes per particle follow the slope of 2Qx − Qy. **Positive δ:** that of coupling.
- **Tune diagram of the main lines:** same shape as the measured one, with the bend at positive δ.
- **Half of the beam lost** at δ = −4.85e-3 (MD −3.9 to −4.4e-3) and +7.2e-3 (MD +6.4 to +6.6e-3).
- **Crossing 4 times slower, same particles:** more exchange. rms ΔJx 0.62 → 1.12 µm, ΔJy 0.24 → 0.41 µm: factor 1.7 (95 %: 1.3 to 2.3).

Single particles closer to the resonance, all 50 sets (`studies/emittance_exchange`, one-particle test): with Qx = 20.108 (2Qx − Qy
0.005 from the resonance) the 2Qx − Qy line is 10 times higher than at 20.133, and the rolls ×1 still add at most 1.1 % to it, in
proportion to |h2001|.

## 10. Still to do

- Calculate f2001 with an OMC tool or MAD-NG and compare it with h2001.
- What drives 2Qx − Qy in this machine: runs without quad rolls and without vertical orbit (without sextupole rolls: done, the line stays).
- RF sweep with all 50 sets and 2000 particles each: `studies/emittance_exchange` (HTCondor).

## Sources

| what | source | checked? |
|---|---|---|
| Lines of an RDT in the spectrum | `omc3/optics_measurements/rdt.py`, version 0.29.0 | code read and run |
| Equations behind it | [A. Franchi, PhD thesis, GSI-Diss-2006-07](https://repository.gsi.de/record/55413/files/GSI-Diss-2006-07.pdf), eqs. 3.27 and 3.28 | cited by `omc3`; thesis itself not opened |
| Driving term as a sum over the magnets | G. Guignard's resonance theory | from memory; **exact reference to be added** |
| Actions, conserved quantities (section 7) | standard resonance theory | written out by hand; **reference to be added** |
| Line amplitudes, agreement with the formula | `formula_test/results.csv`, `roll_comparison/results.csv` | our tracking |
