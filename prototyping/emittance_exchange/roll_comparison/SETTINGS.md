# Settings of the tracking (`track.py`)

**No sweep**: tunes and momentum are fixed during the whole run.

- **Particles:** 2, relative to the closed orbit, εn = 2 µm: one starts at x = 3 σ, y = 0; the other at 3 σ in x and in y
- **Turns:** 6000; x, px, y, py saved every turn at the start of the line
- **Momentum:** δ = 0, RF off, no synchrotron motion
- **Tunes:** Qx = 20.13 or 20.10, Qy = 20.18 (matched without sextupole rolls, not rematched with them); ξ = 1.0 / 1.0
- **Sextupole rolls:** none; the 3 strongest and 3 weakest sets of `../sext_rolls.json`, ×1 (100 µrad rms) and ×100 (10 mrad rms)
- **Bare machine:** `orbit-model2/sps_inj_q20.json` (still has its vertical dogleg at 518)
- **May 2026 machine:** `orbit-model2/lines/20260526_dpp_0/step3a_q1_qr3.json` + errors `md_20260526`
- **No** TIDP, scattering or collective effects

Lines to look for in y: 2Qx (from 2Qx − Qy; falls on Qy at the resonance), −2Qy (from 3Qy = 61; falls on Qy at the
resonance), Qx (linear coupling).
