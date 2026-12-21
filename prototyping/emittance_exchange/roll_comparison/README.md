# Do the sextupole roll sets give a different spectrum?

The 3 strongest (`sr41`, `sr30`, `sr49`) and 3 weakest (`sr4`, `sr40`, `sr17`) sets of the 2Qx − Qy ranking, ×1 and ×100, in the
bare machine and the May 2026 machine. Fixed tunes, **no sweep**; settings in `SETTINGS.md`.

```bash
for k in simple real; do for q in 20.13 20.10; do python track.py $k $q 3 & done; done; wait
python analyse.py
```

- `data/`: x, px, y, py per turn (not in git)
- `results.csv`: amplitude of each line, and its change with respect to the case without sextupole rolls
- `plots/lines_Qx20.13.png`, `plots/lines_Qx20.10.png`: lines of f2001 (x), f0210, f0030 and f0110 (y) per set
- `plots/spectra_simple.png`, `plots/spectra_real.png`: spectra of x and y, tunes 0-1

Signal x − i px (normalised with β and α), so no folding. Which line belongs to which resonance: the OMC rule, see `../README.md`
(the script takes it from `omc3`). Spectra are normalised to the main line, as in OMC.

## Results: May 2026 machine, particle starting at 3σ in x and y, amplitude in y [µm]

| set | 2Qx line, Qx = 20.13 | 2Qx line, Qx = 20.10 | −2Qy line, 20.13 | Qx line, 20.13 | (−1, 1) line in x, 20.13 |
|---|---|---|---|---|---|
| without rolls | 22.8 | 78.8 | 3.15 | 553 | 71.0 |
| sr41 ×1 | 22.7 | 78.6 | 3.16 | 554 | 70.8 |
| sr30 ×1 | 22.7 | 78.4 | 3.14 | 553 | 70.7 |
| sr49 ×1 | 22.9 | 79.1 | 3.15 | 553 | 71.3 |
| sr4 ×1 | 22.8 | 78.8 | 3.15 | 554 | 71.0 |
| sr40 ×1 | 22.8 | 78.8 | 3.15 | 554 | 71.0 |
| sr17 ×1 | 22.8 | 78.8 | 3.16 | 554 | 71.0 |
| sr41 ×100 | 16.9 | 66.5 | 5.38 | 557 | 56.2 |
| sr30 ×100 | 15.6 | 46.7 | 2.39 | 546 | 40.8 |
| sr49 ×100 | 30.0 | 112.4 | 3.54 | 543 | 100.3 |
| sr4 ×100 | 24.1 | 81.2 | 3.43 | 557 | 75.7 |
| sr40 ×100 | 22.7 | 80.7 | 4.07 | 558 | 70.4 |
| sr17 ×100 | 22.5 | 79.1 | 4.33 | 558 | 70.2 |

- ×1: no visible difference between the sets, or with the case without rolls (2Qx line: at most 0.5 %).
- ×100: the strongest sets change the 2Qx line by 26-32 % at 20.13 and 16-43 % at 20.10 (up or down, depending on the phase
  with respect to the line that is already there); the weakest by at most 6 %.
- The (−1, 1) line in x, the other sign of 2Qx − Qy, shows the same: at most 0.5 % at ×1; at ×100 21-43 % for the strongest
  sets, at most 7 % for the weakest.
- The −2Qy line does not follow the ranking: that one is only for 2Qx − Qy.
- The Qx line (coupling) changes by less than 2.5 %, also at ×100.

Limits: single particles at fixed tunes and δ = 0. Not an RF sweep, no emittance exchange tested.
