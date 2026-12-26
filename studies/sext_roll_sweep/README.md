# Sextupole roll sweep (prepared 26 Dec 2026)

Does the set of sextupole rolls change the losses, the emittances and the third-order lines in the spectra during the RF
sweep? Same machine, beam, sweep and output as `coupling_sweep` (the scripts and data are copies of it), at one coupling,
with the sextupole roll sets of `emittance_exchange`.

- Machine: 16 June 2025 orbit (LSA correctors + quad shifts), quad rolls `c0.02_qr1` (|C−| 0.0179 on this orbit, matched
  for 0.02 on 19 Aug 2026), tunes 20.133 / 20.204, chromaticities 0.93 / 0.23 (fitted on the BBQ), May 2026 errors, one
  sextupole roll set (`data/sext_rolls.json`, 100 µrad rms on lsf, lsd) or none.
- Beam: 2 µm, σz 0.224 m, matched; seeds 0–99 per case.
- Sweep: full 3370 Hz (−32 mm radial steering) at 0.03125 Hz/turn (MD speed), 107 900 turns.
- Saved: as `coupling_sweep` (sums per turn, J per block, losses, 5 particles turn by turn per job).

Cases: `none` and the 49 roll sets of `emittance_exchange` other than sr41, ordered by skewness (|h2001| / median of the 50
sets). sr41 at this coupling is `coupling_sweep/cminus_c0.02`: same line and same seeds, so its jobs 0–99 are the same
5000 particles as a case here would be.

**To do in the comparison:** add sr41 from `coupling_sweep/cminus_c0.02` to every comparison of these cases (intensity,
emittances, lines), using only its jobs with seeds 0–99 (`seeds` in the combined file), so that it has the same 5000
particles as the other cases.

50 cases × 100 jobs × 50 particles = 5000 jobs, 5000 particles per case. Single core; from `coupling_sweep`, 5.3–16.4 h
and 650–810 MB per job.

Local test (26 Dec): `none`, 500 turns, 50 particles: no sextupole rolls, |C−| 0.0179, tunes as above.

Submit on lxplus from the EOS copy: `./submit.sh`. Post-processing: `../coupling_sweep/results/combine.py` and `plots.py`
work as they are (`python combine.py ../studies/sext_roll_sweep combined`).
