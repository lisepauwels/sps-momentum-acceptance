# Settings of the tracking (`track.py`)

**No sweep**: tunes and momentum are fixed during the whole run.

- **Particle:** 1, starts at x = 3 σ (8.4 mm at the start of the line), y = 0 relative to the closed orbit, εn = 2 µm
- **Turns:** 6000, x and y saved every turn at the start of the line
- **Momentum:** δ = 0, RF off (all cavities at 0 V), no synchrotron motion
- **Tunes:** Qx = 20.13 or 20.10, Qy = 20.18 (matched in 4d, without sextupole rolls, not rematched with them)
- **Chromaticity:** ξ = 1.0 / 1.0
- **Bare machine:** `orbit-model2/sps_inj_q20.json` (still has its vertical dogleg at 518)
- **May 2026 machine:** `orbit-model2/lines/20260526_dpp_0/step3a_q1_qr3.json` + errors `md_20260526`
- **Sextupole rolls:** none; `sr41` ×1, ×10, ×100; `sr30`, `sr27`, `sr4`, `sr17` ×10 (×1 = 100 µrad rms)
- **No** TIDP, scattering or collective effects

Spectrum: FFT of all 6000 turns, Hann window, mean removed. Tunes above 0.5 appear at 1 − q: 3Qy = 60.54 is at 0.46.

y stays below about 1 mm (it starts at 0), so lines that need vertical amplitude (2Qy, 3Qy) are practically not excited.
