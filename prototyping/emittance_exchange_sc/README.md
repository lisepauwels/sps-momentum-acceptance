# Emittance exchange with space charge (prototype)

The RF sweep of `studies/emittance_exchange` (same machine, sweep, monitor and TIDP; config `sr41`, the highest
skewness), with space charge. Question: does space charge explain why we see more coupling than the simulation without it?

```bash
python make_schedule.py ../../studies/emittance_exchange/results/combined/sr41.npz run0_sr41   # schedule from the scan without SC
python sc_sweep.py --sc scheduled --schedule schedules/run0_sr41.npz --threads 12        # run 1, local
python sc_sweep.py --sc frozen       # lenses fixed at δ = 0, for comparison
python sc_sweep.py --sc none         # no space charge, same script
```

Outputs: `outputs/sc_<sc>[_<schedule>]_<config>_n<particles>_seed<seed>.npz`, in the format of the study (so
`make_schedule.py` and the study post-processing read them). Run from this folder, in the conda env `xcoll`.

## Which space-charge model, and why

Space-charge simulations answer two different questions:

1. **What does the field of the beam do to the single-particle dynamics?** Incoherent tune shift (about −0.1 in both
   planes at 2e11, from `prototyping/integer_stopband`), tune spread with amplitude, which particles cross 2Qx − Qy
   or enter the stopband, and when. The field is close to that of a Gaussian beam of known parameters: it is put in
   as *frozen lenses* and a few test particles are tracked through it. The number of particles only sets the
   statistics, as without space charge. This is how long-term space-charge and resonance studies are usually done.
2. **How does the field change when the beam changes, and how does that feed back?** Emittance growth that changes the
   field, coherent modes, halo. The field must then come from the particles themselves: *PIC* (particle in cell).
   PIC builds the field each turn from N samples on a grid; its noise goes as 1/√(particles per cell) and acts like an
   artificial diffusion (emittance growth). Over thousands of turns this needs 1e5–1e6 particles (usually on GPU),
   all in one job: the bunch cannot be split over seeds.

The coupling question is mostly question 1. So: frozen lenses, with a manual feedback for question 2.

### What a frozen lens is

At each of the 540 lenses around the ring (xfields `SpaceChargeBiGaussian`), a Gaussian field given by:

- **intensity**: the real 2e11 p with the line density λ(z) of the bunch. It is an input, not computed from the
  macroparticles: with 50 particles per job every particle still sees the field of a 2e11 bunch;
- **size** σx, σy: from β, D, ε and δ_rms;
- **centre**: the closed orbit.

### What the sweep changes

- **The tune, through chromaticity: no problem.** The lattice gives every particle its chromatic tune and the lens
  adds the space-charge detuning on top. This is *not* the reason a plain frozen model fails here.
- **The centre of the beam moves by D δ: the real problem.** At δ = −6e-3 that is 1–2 cm where D is large, a lot more
  than σ (a few mm). A lens fixed at the δ = 0 orbit ends up on the edge of the beam: wrong dipole kicks and wrong
  detuning. The same holds for a fixed PIC grid (the xfields PIC grid is fixed around the design orbit).
- **The size: second order.** β(δ) (chromatic beta beating), the εx ↔ εy exchange (a few %), losses that remove the
  tails and the charge.

### Ways to make the lenses follow the sweep

- **Quasi-frozen** (xfields): every lens measures its mean and σ every turn from the particles passing through. With
  50 particles per job these are noisy (mean ~σ/7, σ ~10 %): it needs many particles in one job, as PIC.
- **Scheduled (used here)**: the lens parameters are computed beforehand and set every `--update` turns (100):
  - centre: closed orbit at the δ of the sweep (twiss4d without lenses, on a δ grid of 2.5e-4);
  - size: σ = √(β(δ) ε(turn) + (D(δ) δ_rms(turn))²);
  - charge: 2e11 × surviving fraction (turn).

  ε(turn), δ_rms(turn) and the surviving fraction come from the schedule (`make_schedule.py`). The fields are smooth
  and realistic, with no noise from the number of particles, and it runs as the study does: 50 particles × 40 jobs,
  one core each, on HTCondor.

### Manual feedback (iterations)

The schedule is not self-consistent: if space charge changes the emittance exchange or the losses, the lenses do not
know. Feedback by hand:

- **run 0**: no space charge, the full scan of the study (`studies/emittance_exchange/results/combined/sr41.npz`);
- **run 1**: lenses scheduled from run 0 (`schedules/run0_sr41.npz`);
- **run 2**: lenses scheduled from run 1 (`python make_schedule.py <combined run 1> run1_sr41`);
- stop when run 2 is close to run 1 (usually after one or two iterations).

In the schedule, ε is the mean action of the particles alive at that turn, in normalised coordinates at their own δ
(betatron only: dispersion is in the D δ_rms term), and δ_rms the rms of δ of the alive particles.

### What is left out

- The lens is an upright Gaussian. A coupled beam is tilted in x–y and its real field has a small skew part that
  couples by itself: not in the lenses, and the feedback does not bring it. If the coupling stays below what is
  measured, that is a candidate for the rest.
- The bunch is matched without space charge (as in `prototyping/integer_stopband`), λ(z) and σz are fixed.
- No longitudinal space-charge kick.
