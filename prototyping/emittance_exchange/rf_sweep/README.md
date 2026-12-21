# RF sweep with one sextupole roll set

One bunch of 100 particles, set `sr41` (strongest), RF sweep, turn-by-turn data next to a sextupole. First version of what
`studies/emittance_exchange` does on HTCondor.

| file | |
|---|---|
| `sweep.py` | tracking, several cores; options for tunes, ξ, plane and a slower part of the sweep |
| `analysis.ipynb` | sweep to negative and to positive δ with the tunes of the MD: losses, waterfall, phase space, emittances, exchange per particle, tune diagram |
| `analysis_slow.ipynb` | the same for the negative sweep, with and without the slow part |
| `tune_analysis.py` | lines of the single particles (nafflib) against δ, and tune diagram of the main lines next to the measured one |
| `bbq_comparison.py` | waterfall of the beam centre next to a measured BBQ shot |
| `exchange_speed.py` | exchange per particle, fast against slow |
| `plots/<run>/` | one folder per run, named after tunes and ξ |
| `data/` | output of `sweep.py` (not in git) |
| `archive/` | first version of the notebook |

## Runs

| run | Qx / Qy | ξx / ξy | rolls | sweep |
|---|---|---|---|---|
| `xix1_xiy1` | 20.13 / 20.18 | 1.0 / 1.0 | ×1, ×100 | negative |
| `xix1_xiy0.35` | 20.13 / 20.18 | 1.0 / 0.35 | ×1, ×100 | negative |
| `Qx20.133_Qy20.204_xix0.93_xiy0.23` | 20.133 / 20.204 | 0.93 / 0.23 | ×1 | negative and positive |
| `..._slow-0.001_-0.0025_4x` | the same | the same | ×1 | negative, 4 times slower between δ = −1.0e-3 and −2.5e-3 |

20.133 / 20.204 and ξ 0.93 / 0.23 are the values of the model adapted to the BBQ data of 16 June 2025. The sweep is 0.5 Hz/turn, 16
times faster than in the MD; the windows of the analysis are adapted to that.

Results: `../theory.md`, section 9.
