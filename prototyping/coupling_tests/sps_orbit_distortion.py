"""
sps_orbit_distortion.py
=======================
Tools for generating realistic closed orbit distortions in the SPS Xsuite model
by applying random quadrupole misalignments (x/y shifts), matched to a target
orbit RMS measured by BPMs during Machine Development (MD) sessions.

Physics context
---------------
Shifting a quadrupole transversely generates a dipole kick (feed-down from k1).
The resulting closed orbit distortion, when passing through sextupoles, produces
effective skew-quadrupole feed-down terms that couple the transverse planes.
This is the mechanism under study for the Qx=Qy coupling resonance in the SPS.

Workflow
--------
1. get_bpms()           — identify horizontal and vertical BPM names in the line
2. get_baseline_twiss() — compute reference (unperturbed) closed orbit
3. sigma_clip_rms()     — iterative sigma clipping, reproducing CCC BPM RMS calculation
4. generate_orbit()     — apply quad shifts and iterate to match target BPM RMS
5. plot_orbit()         — plot the closed orbit with BPM overlay (absolute or delta)
6. plot_summary()       — compare RMS and required shift amplitude across seeds

Usage
-----
    import xtrack as xt
    import numpy as np
    from sps_orbit_distortion import *

    quads   = line.get_elements_of_type(xt.Quadrupole)[1]
    bpms_h, bpms_v = get_bpms(line)
    tw0     = get_baseline_twiss(line, quads)

    results, twisses = generate_orbit(
        line, quads, bpms_h, bpms_v, tw0,
        seeds=[1, 2, 3, 4, 5, 42, 100],
        target_rms_x=2.5e-3,
        target_rms_y=1.9e-3,
    )

    for seed in results:
        plot_orbit(seed, twisses[seed], tw0, bpms_h, bpms_v, results[seed],
                   mode='subtracted')   # or mode='real'

    plot_summary(results)
"""

import numpy as np
import matplotlib.pyplot as plt
import xtrack as xt


# ── BPM identification ────────────────────────────────────────────────────────

def get_bpms(line):
    """
    Extract horizontal and vertical BPM names from the Xsuite line table.

    Horizontal BPMs are identified by 'bph' in their name, vertical by 'bpv'.
    Aperture elements (containing 'aper') are excluded.

    Parameters
    ----------
    line : xtrack.Line

    Returns
    -------
    bpms_h : list of str   — horizontal BPM element names
    bpms_v : list of str   — vertical BPM element names
    """
    tt = line.get_table()
    bpms_h, bpms_v = [], []
    for nn in tt.name:
        if 'aper' in nn:
            continue
        if 'bph' in nn:
            bpms_h.append(nn)
        elif 'bpv' in nn:
            bpms_v.append(nn)
    return bpms_h, bpms_v


# ── Baseline orbit ────────────────────────────────────────────────────────────

def get_baseline_twiss(line, quads):
    """
    Compute the closed orbit of the unperturbed line (all quad shifts set to zero).

    This reference orbit (tw0) captures the nominal closed orbit including any
    injection/extraction bumps or residual orbit from the lattice model itself.
    It is subtracted from perturbed twisses before computing RMS, mirroring the
    CCC display which shows the orbit deviation from the golden reference orbit.

    Parameters
    ----------
    line  : xtrack.Line
    quads : list of str — quad element names (from line.get_elements_of_type)

    Returns
    -------
    tw0 : xtrack.TwissTable — baseline twiss with all shifts zeroed
    """
    for name in quads:
        line.element_dict[name].shift_x = 0.0
        line.element_dict[name].shift_y = 0.0
    tw0 = line.twiss()
    print(f"Baseline orbit: rms_x = {np.std(tw0.x)*1e3:.3f} mm, "
          f"rms_y = {np.std(tw0.y)*1e3:.3f} mm")
    return tw0


# ── Sigma clipping ────────────────────────────────────────────────────────────

def sigma_clip_rms(arr, nsigma=3):
    """
    Compute the RMS of an array using iterative sigma clipping.

    Mirrors the CCC BPM RMS calculation: repeatedly remove points beyond
    nsigma * std from the mean until no more points are removed. This
    suppresses genuinely bad BPMs (broken channels, near injection bump)
    without affecting the bulk of the distribution.

    Parameters
    ----------
    arr    : array-like — orbit values at BPM locations [m]
    nsigma : float      — clipping threshold (default 3, as in CCC)

    Returns
    -------
    rms      : float — sigma-clipped RMS [m]
    n_clipped : int  — number of points removed
    mask     : ndarray of bool — True = kept, False = clipped
    """
    arr  = np.asarray(arr, dtype=float)
    kept = np.ones(len(arr), dtype=bool)
    while True:
        sub       = arr[kept]
        mean, std = np.mean(sub), np.std(sub)
        new_kept  = kept.copy()
        new_kept[kept] = np.abs(sub - mean) < nsigma * std
        if np.array_equal(new_kept, kept):
            break
        kept = new_kept
    return np.std(arr[kept]), int((~kept).sum()), kept


# ── Orbit generation ──────────────────────────────────────────────────────────

def generate_orbit(line, quads, bpms_h, bpms_v, tw0,
                   seeds=(1, 2, 3, 4, 5, 42, 100),
                   target_rms_x=2.5e-3,
                   target_rms_y=1.9e-3,
                   n_iter=8,
                   n_sigma_clip=3,
                   shift_rms_init=100e-6):
    """
    Generate closed orbit distortions by applying random quad x/y shifts,
    iteratively rescaled so that the BPM-sampled, sigma-clipped, baseline-
    subtracted orbit RMS matches the target values.

    Rescaling principle (linear orbit response):
        orbit_rms(alpha * shifts) ≈ alpha * orbit_rms(shifts)
    so the correction factor at each iteration is simply target/current_rms.
    Iteration is needed because the linearity is approximate; convergence
    is typically achieved within 3-4 steps.

    The baseline orbit tw0 is subtracted before computing the RMS to match
    the CCC display convention (deviation from golden orbit).

    Parameters
    ----------
    line          : xtrack.Line
    quads         : list of str     — quad element names
    bpms_h        : list of str     — horizontal BPM names
    bpms_v        : list of str     — vertical BPM names
    tw0           : xtrack.TwissTable — baseline (unperturbed) twiss
    seeds         : iterable of int — random seeds defining different machine realisations
    target_rms_x  : float           — target horizontal BPM RMS [m]
    target_rms_y  : float           — target vertical BPM RMS [m]
    n_iter        : int             — number of rescaling iterations (default 8)
    n_sigma_clip  : float           — sigma clipping threshold (default 3)
    shift_rms_init: float           — initial guess for quad shift sigma [m]

    Returns
    -------
    results : dict  — keyed by seed, each value is a dict with:
                      rms_x_bpm, rms_y_bpm   — final BPM RMS after clipping [m]
                      rms_x_full, rms_y_full  — full twiss RMS (baseline subtracted) [m]
                      n_clip_x, n_clip_y      — number of BPMs clipped
                      shift_rms_x, shift_rms_y — converged quad shift sigma [m]
    twisses : dict  — keyed by seed, each value is the final xtrack.TwissTable
    """
    results = {}
    twisses = {}

    for seed in seeds:
        rng = np.random.default_rng(seed)

        # Draw unit-normal pattern once — fixed for this seed.
        # shift_rms_x/y is the amplitude that gets iteratively adjusted.
        raw_shifts_x = {name: rng.normal(0, 1) for name in quads}
        raw_shifts_y = {name: rng.normal(0, 1) for name in quads}

        shift_rms_x = shift_rms_init
        shift_rms_y = shift_rms_init

        for i in range(n_iter):
            for name in quads:
                line.element_dict[name].shift_x = raw_shifts_x[name] * shift_rms_x
                line.element_dict[name].shift_y = raw_shifts_y[name] * shift_rms_y

            tw = line.twiss()

            # Baseline subtraction before RMS computation
            x_bpm = tw.rows[bpms_h].x - tw0.rows[bpms_h].x
            y_bpm = tw.rows[bpms_v].y - tw0.rows[bpms_v].y

            rms_x_bpm, _, _ = sigma_clip_rms(x_bpm, n_sigma_clip)
            rms_y_bpm, _, _ = sigma_clip_rms(y_bpm, n_sigma_clip)

            shift_rms_x *= target_rms_x / rms_x_bpm
            shift_rms_y *= target_rms_y / rms_y_bpm

        # Final evaluation
        x_bpm = tw.rows[bpms_h].x - tw0.rows[bpms_h].x
        y_bpm = tw.rows[bpms_v].y - tw0.rows[bpms_v].y
        rms_x_bpm, n_clip_x, _ = sigma_clip_rms(x_bpm, n_sigma_clip)
        rms_y_bpm, n_clip_y, _ = sigma_clip_rms(y_bpm, n_sigma_clip)

        results[seed] = dict(
            rms_x_bpm    = rms_x_bpm,
            rms_y_bpm    = rms_y_bpm,
            rms_x_full   = np.std(tw.x - tw0.x),
            rms_y_full   = np.std(tw.y - tw0.y),
            n_clip_x     = n_clip_x,
            n_clip_y     = n_clip_y,
            shift_rms_x  = shift_rms_x,
            shift_rms_y  = shift_rms_y,
        )
        twisses[seed] = tw

        print(f"seed {seed:>3d} | "
              f"BPM rms x={rms_x_bpm*1e3:.3f} mm (clip {n_clip_x}) | "
              f"BPM rms y={rms_y_bpm*1e3:.3f} mm (clip {n_clip_y}) | "
              f"full rms x={results[seed]['rms_x_full']*1e3:.3f} mm | "
              f"full rms y={results[seed]['rms_y_full']*1e3:.3f} mm | "
              f"σ_shift_x={shift_rms_x*1e6:.1f} µm | "
              f"σ_shift_y={shift_rms_y*1e6:.1f} µm")

    return results, twisses


# ── Per-seed orbit plot ───────────────────────────────────────────────────────

def plot_orbit(seed, tw, tw0, bpms_h, bpms_v, res,
               mode='subtracted', n_sigma_clip=3):
    """
    Plot the closed orbit for a single seed, with BPM positions overlaid.

    BPMs are coloured green (kept) or red (clipped) based on iterative sigma
    clipping applied to the baseline-subtracted BPM orbit, regardless of
    the display mode chosen.

    Parameters
    ----------
    seed         : int                — random seed label (for plot title)
    tw           : xtrack.TwissTable  — perturbed twiss for this seed
    tw0          : xtrack.TwissTable  — baseline (unperturbed) twiss
    bpms_h       : list of str        — horizontal BPM names
    bpms_v       : list of str        — vertical BPM names
    res          : dict               — results dict entry for this seed
    mode         : str                — 'real'      → plot absolute orbit tw.x / tw.y
                                        'subtracted' → plot tw.x - tw0.x / tw.y - tw0.y
    n_sigma_clip : float              — sigma clipping threshold (default 3)
    """
    # Clipping masks always computed on baseline-subtracted BPM orbit
    x_bpm_delta = tw.rows[bpms_h].x - tw0.rows[bpms_h].x
    y_bpm_delta = tw.rows[bpms_v].y - tw0.rows[bpms_v].y
    _, _, mask_x = sigma_clip_rms(x_bpm_delta, n_sigma_clip)
    _, _, mask_y = sigma_clip_rms(y_bpm_delta, n_sigma_clip)

    s_bpms_h = tw.rows[bpms_h].s
    s_bpms_v = tw.rows[bpms_v].s

    # Choose what to display based on mode
    if mode == 'real':
        x_line   = tw.x
        y_line   = tw.y
        x_bpm_plot = tw.rows[bpms_h].x
        y_bpm_plot = tw.rows[bpms_v].y
        ylabel_x, ylabel_y = 'x [mm]', 'y [mm]'
    else:  # 'subtracted'
        x_line   = tw.x - tw0.x
        y_line   = tw.y - tw0.y
        x_bpm_plot = x_bpm_delta
        y_bpm_plot = y_bpm_delta
        ylabel_x, ylabel_y = 'Δx [mm]', 'Δy [mm]'

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 6), sharex=False)
    fig.suptitle(
        f"Seed {seed}  |  "
        f"BPM rms x = {res['rms_x_bpm']*1e3:.2f} mm  "
        f"(full Δ: {res['rms_x_full']*1e3:.2f} mm)  |  "
        f"BPM rms y = {res['rms_y_bpm']*1e3:.2f} mm  "
        f"(full Δ: {res['rms_y_full']*1e3:.2f} mm)  |  "
        f"mode: {mode}",
        fontsize=10
    )

    ax1.plot(tw.s, x_line * 1e3, color='steelblue', lw=0.7, alpha=0.6, label='full orbit')
    ax1.scatter(s_bpms_h[mask_x],  x_bpm_plot[mask_x]  * 1e3,
                color='green', s=12, zorder=3, label='BPM kept')
    ax1.scatter(s_bpms_h[~mask_x], x_bpm_plot[~mask_x] * 1e3,
                color='red', s=20, zorder=4, marker='x', label='BPM clipped')
    ax1.axhline(0, color='k', lw=0.4)
    ax1.set_ylabel(ylabel_x)
    ax1.legend(fontsize=8, loc='upper right')

    ax2.plot(tw.s, y_line * 1e3, color='darkorange', lw=0.7, alpha=0.6, label='full orbit')
    ax2.scatter(s_bpms_v[mask_y],  y_bpm_plot[mask_y]  * 1e3,
                color='green', s=12, zorder=3, label='BPM kept')
    ax2.scatter(s_bpms_v[~mask_y], y_bpm_plot[~mask_y] * 1e3,
                color='red', s=20, zorder=4, marker='x', label='BPM clipped')
    ax2.axhline(0, color='k', lw=0.4)
    ax2.set_ylabel(ylabel_y)
    ax2.set_xlabel('s [m]')
    ax2.legend(fontsize=8, loc='upper right')

    plt.tight_layout()
    plt.show()


# ── Summary plot across seeds ─────────────────────────────────────────────────

def plot_summary(results, target_rms_x=2.5e-3, target_rms_y=1.9e-3):
    """
    Bar chart summary comparing orbit RMS and required quad shift amplitude
    across all seeds.

    Three panels:
      Left   — BPM orbit RMS (sigma-clipped, baseline-subtracted) vs targets
      Middle — Full twiss orbit RMS (baseline-subtracted) for context
      Right  — Converged quad shift sigma (σ_shift) — physically meaningful:
               this is the estimated quad misalignment needed to reproduce the MD orbit

    Parameters
    ----------
    results       : dict  — output of generate_orbit()
    target_rms_x  : float — horizontal target RMS [m] (for reference line)
    target_rms_y  : float — vertical target RMS [m] (for reference line)
    """
    seeds       = list(results.keys())
    x_bpm       = np.array([results[s]['rms_x_bpm']   * 1e3 for s in seeds])
    y_bpm       = np.array([results[s]['rms_y_bpm']   * 1e3 for s in seeds])
    x_full      = np.array([results[s]['rms_x_full']  * 1e3 for s in seeds])
    y_full      = np.array([results[s]['rms_y_full']  * 1e3 for s in seeds])
    sx          = np.array([results[s]['shift_rms_x'] * 1e6 for s in seeds])
    sy          = np.array([results[s]['shift_rms_y'] * 1e6 for s in seeds])

    seed_labels = [str(s) for s in seeds]
    x_pos       = np.arange(len(seeds))
    w           = 0.35

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    ax = axes[0]
    ax.bar(x_pos - w/2, x_bpm, w, label='x', color='steelblue')
    ax.bar(x_pos + w/2, y_bpm, w, label='y', color='darkorange')
    ax.axhline(target_rms_x * 1e3, color='steelblue',  ls='--', lw=1,
               label=f'target x = {target_rms_x*1e3:.1f} mm')
    ax.axhline(target_rms_y * 1e3, color='darkorange', ls='--', lw=1,
               label=f'target y = {target_rms_y*1e3:.1f} mm')
    ax.set_xticks(x_pos); ax.set_xticklabels(seed_labels)
    ax.set_xlabel('seed'); ax.set_ylabel('RMS [mm]')
    ax.set_title('BPM orbit RMS (sigma-clipped, Δ orbit)')
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.bar(x_pos - w/2, x_full, w, label='x', color='steelblue')
    ax.bar(x_pos + w/2, y_full, w, label='y', color='darkorange')
    ax.set_xticks(x_pos); ax.set_xticklabels(seed_labels)
    ax.set_xlabel('seed'); ax.set_ylabel('RMS [mm]')
    ax.set_title('Full twiss orbit RMS (Δ orbit)')
    ax.legend(fontsize=8)

    ax = axes[2]
    ax.bar(x_pos - w/2, sx, w, label='x', color='steelblue')
    ax.bar(x_pos + w/2, sy, w, label='y', color='darkorange')
    ax.set_xticks(x_pos); ax.set_xticklabels(seed_labels)
    ax.set_xlabel('seed'); ax.set_ylabel('σ_shift [µm]')
    ax.set_title('Required quad displacement σ')
    ax.legend(fontsize=8)

    plt.tight_layout()
    plt.show()