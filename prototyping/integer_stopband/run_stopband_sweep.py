"""
Tune sweep towards the integer stopband, for every saved orbit (script version of tune_sweep.ipynb).

Per orbit:
    line (sps_with_aperture_inj_q20.json, sagitta-corrected) -> RF (one 200 MHz cavity, 3 MV)
    -> May 2026 error model -> orbit (quad shifts of orbits/<name>.json) + quad rolls (always)
    -> tune/chroma match (20.13/20.18, xi 0.505/0.300) -> TIDP -> matched Gaussian bunch
    -> qh_setvalue swept linearly in time (time-dependent knob) -> tracking with scattering.

The orbit's own knobs (tune/chroma of its day) and its fitted delta are not used: every orbit is
tracked at the same working point, around delta = 0.

Outputs (outputs/):
    death_turns_<orbit>.json       at_turn, state, delta of every particle + settings, optics, orbit rms
                                   (death_turns_no_orbit.json: no orbit, quad rolls only;
                                   death_turns_no_orbit_notebook.json: first notebook run, no rolls and
                                   TIDP in metres by mistake, i.e. no TIDP; only at_turn, plotted for reference)
    plots/<orbit>_tune_diagram.png lost particles at the tune knobs of their turn of loss
    plots/<orbit>_lost_vs_qx.png   cumulative lost fraction vs Qx, and per Qx bin
    plots/overview_by_name.png     cumulative lost fraction vs Qx, all runs, legend = orbit name
    plots/overview_by_rms_{x,y}.png  same, sorted and coloured (plasma) by the orbit rms in x / y
    plots/overview_by_qd_margin.png  same, by the smallest distance orbit - negative QD aperture edge
    qd_margins.json                per run: that distance (mm), at which QD, and per QD

    python run_stopband_sweep.py                        # all orbits not done yet, then the plots
    python run_stopband_sweep.py --orbits 20260819      # some orbits (name "none": no orbit)
    python run_stopband_sweep.py --plots-only           # only redo the plots from the saved files
    python run_stopband_sweep.py --qd-margins           # QD margins of every run (once), then the plots
    python run_stopband_sweep.py --force                # redo orbits already done

With frozen space charge (--spacecharge): outputs in archive_sc/outputs_sc/ (same files and plots), and
    - no TIDP: a collimator cannot be sliced by the space-charge installation, so no scattering either
    - frozen space-charge lenses (xfields SpaceChargeBiGaussian, 540, installed after the match and after
      generating the bunch, which is matched without space charge): 2e11 p, 2 um, sigma_z = 0.224 m.
      The lenses are set once (closed orbit and beam sizes at Q = 20.13) and do not follow the sweep.
    - same knob sweep by default (qh_setvalue 20.13 -> 20.00): the knob is the machine setting; the core of
      the bunch is ~0.1 below it in both planes (twiss with space charge, stored in the output).
    python run_stopband_sweep.py --spacecharge [--orbits ...] [--plots-only]

More dynamic space charge (outputs in archive_sc/outputs_sc_<model>[_upd<N>]/):
    --sc-model quasi-frozen   xfields quasi-frozen: every lens re-centres AND re-sizes on the particles
                              passing through it, every turn (mean and rms in x and y; collective, slower)
    --sc-update N             every N turns, the intensity of the lenses is scaled to the surviving
                              fraction (frozen/quasi-frozen otherwise keep the full 2e11 after losses)
    python run_stopband_sweep.py --spacecharge --sc-model quasi-frozen --sc-update 100 --orbits none
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import xcoll as xc  # noqa: E402
import xfields as xf  # noqa: E402
import xobjects as xo  # noqa: E402
import xpart as xp  # noqa: E402
import xtrack as xt  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "helper_functions" / "tune_diagram_helpers"))
import orbits as O  # noqa: E402
from tune_diagram import TuneDiagram  # noqa: E402

OUT = HERE / "outputs"
PLOTS = OUT / "plots"
LINE_PATH = O.LINE                      # sps_with_aperture_inj_q20.json

QX, QY = 20.13, 20.18
XI_X, XI_Y = 0.505, 0.300               # normalised chromaticity: dq = xi * q
QUAD_ROLL = "qr2"                       # quad_rolls.json, set fitted on 19 Aug 2026 (148 urad rms)

NUM_PARTICLES = 1000
NUM_TURNS = 3000
DQX_TOTAL = -0.13                       # Qx sweep over NUM_TURNS (qh_setvalue)
NEMITT_X = NEMITT_Y = 2e-6
SIGMA_Z = 0.224

TIDP_AP_TOT = 147e-3                    # m, full gap of the TIDP
TIDP_BLOCK_MVT = 29e-3                  # m, block movement
# the 24 QDs that can be horizontal bottlenecks (bump locations of sps-offmom-scans/bump_locations.py)
BOTTLENECK_QDS = ["11110", "12510", "21110", "22510", "31110", "32510", "41110", "42510", "51110", "52510",
                  "61110", "62510", "63510", "10110", "13510", "20110", "23510", "30110", "33510", "40110",
                  "43510", "50110", "53510", "60110"]
QD_MARGINS = HERE / "outputs" / "qd_margins.json"
# frozen space charge (--spacecharge)
SC_INTENSITY = 2e11
SC_NEMITT_X = SC_NEMITT_Y = 2.0e-6
SC_SIGMA_Z = 0.224
SC_NUM_INTERACTIONS = 540
ARCHIVE_SC = HERE / "archive_sc"         # space-charge work (archived)
OUT_SC = ARCHIVE_SC / "outputs_sc"
NO_ORBIT = "none"                       # orbit name for a run without orbit (file death_turns_no_orbit.json)


# ---------------------------------------------------------------- line set-up
def install_new_model_errors(line):
    """May 2026 fitted multipoles (prototyping/new_model_sweeps/generate_sweep_map.py); knl overwritten."""
    env = line.env
    tte = env.elements.get_table()
    mask_rbends = tte.element_type == "RBend"
    mask_quads = tte.element_type == "Quadrupole"
    mba = tte.rows[mask_rbends].rows["mba.*"].name
    mbb = tte.rows[mask_rbends].rows["mbb.*"].name
    qf = tte.rows[mask_quads].rows["qf.*"].name
    qd = tte.rows[mask_quads].rows["qd.*"].name
    for nn in mba:
        env[nn].knl = np.array([0., 0., 8.92863062376558e-06, 0., -1.6271899631371554, 0.])
    for nn in mbb:
        env[nn].knl = np.array([0., 0., -2.606543641240525e-05, 0., -1.1800693058580867, 0.])
    for nn in qf:
        env[nn].knl = np.array([0., 0., 0., 0.025520870077609926, 0., -114.8869977018476])
    for nn in qd:
        env[nn].knl = np.array([0., 0., 0., -0.029783873625363777, 0., -749.9978975055122])


def install_orbit(line, name, roll=QUAD_ROLL):
    """Quad shifts of orbits/<name>.json (totals, doglegs included) + quad rolls (always).
    name = NO_ORBIT: rolls only. The orbit's own knobs are not set (re-matched afterwards)."""
    rolls = O.load_quad_rolls(roll)
    if name == NO_ORBIT:
        for n, r in rolls.items():
            line.element_dict[n].rot_s_rad = r
        return None
    return O.apply_orbit(line, name, rolls=rolls, knobs=False)


def match_tune_chroma(line):
    env = line.env
    env["qph_setvalue"] = 0.0
    env["qpv_setvalue"] = 0.0
    line.match(
        method="6d",
        vary=[xt.VaryList(["kqf0", "kqd0"], step=1e-8, tag="quad"),
              xt.VaryList(["qph_setvalue", "qpv_setvalue"], step=1e-4, tag="sext")],
        targets=[xt.TargetSet(qx=QX, qy=QY, tol=1e-6, tag="tune"),
                 xt.TargetSet(dqx=XI_X * QX, dqy=XI_Y * QY, tol=1e-2, tag="chrom")],
    )


def install_tidp(line):
    line.discard_tracker()
    tidp = xc.EverestCollimator(length=4.3, material=xc.materials.CarbonFibreComposite,
                                jaw_L=TIDP_AP_TOT / 2 + TIDP_BLOCK_MVT, jaw_R=-TIDP_AP_TOT / 2 + TIDP_BLOCK_MVT)
    line.xcoll.collimators.install(names=["tidp.11434"], elements=[tidp])


def spacecharge_elements(line):
    return [nn for nn, ee in zip(line.element_names, line.elements) if isinstance(ee, xf.SpaceChargeBiGaussian)]


def set_spacecharge_intensity(line, intensity):
    for nn in spacecharge_elements(line):
        line[nn].longitudinal_profile.number_of_particles = intensity


def sc_out_dir(model, update):
    if model == "frozen" and not update:
        return OUT_SC
    return ARCHIVE_SC / (f"outputs_sc_{model.replace('-', '_')}" + (f"_upd{update}" if update else ""))


def install_frozen_spacecharge(line):
    """Frozen space-charge lenses (xfields), centred on the closed orbit and sized with the optics of the
    line as it is now; delta_rms from a matched bunch. Discards the tracker."""
    lprofile = xf.LongitudinalProfileQGaussian(number_of_particles=SC_INTENSITY, sigma_z=SC_SIGMA_Z,
                                               z0=0., q_parameter=1.)
    xf.install_spacecharge_frozen(line=line, longitudinal_profile=lprofile, nemitt_x=SC_NEMITT_X,
                                  nemitt_y=SC_NEMITT_Y, sigma_z=SC_SIGMA_Z,
                                  num_spacecharge_interactions=SC_NUM_INTERACTIONS)
    line.build_tracker()


def bpm_rms(tw):
    """rms closed orbit at the BPMs (bph/bpv), mm"""
    mask = np.array([n.startswith(("bph.", "bpv.")) for n in tw.name])
    return float(np.sqrt(np.mean(tw.x[mask] ** 2)) * 1e3), float(np.sqrt(np.mean(tw.y[mask] ** 2)) * 1e3)


# ---------------------------------------------------------------- one run
def prepare_line(name):
    """Line of one run up to the tune/chroma match (no TIDP): RF, errors, orbit + rolls, match."""
    line = xt.load(LINE_PATH)
    _, cavity_names = line.get_elements_of_type(xt.Cavity)
    for cav in cavity_names:
        line[cav].frequency = 200e6
        line[cav].lag = 180
        line[cav].voltage = 0
    line["actcse.31632"].voltage = 3.0e6
    install_new_model_errors(line)
    orbit = install_orbit(line, name)
    match_tune_chroma(line)
    return line, orbit


def qd_margin(line, tw=None):
    """Smallest distance between the closed orbit and the negative (inner) horizontal edge of the QD
    apertures, over the 24 QDs of BOTTLENECK_QDS (entry and exit aperture of each), at delta = 0.
    QD aperture: LimitEllipse (circle, a = b = 41.5 mm); negative edge at the orbit height:
    x_edge = shift_x - a * sqrt(1 - ((y - shift_y) / b)^2); margin = x - x_edge."""
    tw = tw if tw is not None else line.twiss(method="6d")
    idx = {n: i for i, n in enumerate(tw.name)}
    per_qd = {}
    for qd in BOTTLENECK_QDS:
        vals = []
        for end in ("a", "b"):
            n = f"veqd.{qd}.{end}_aper"
            ap = line.element_dict[n]
            x, y = tw.x[idx[n]], tw.y[idx[n]]
            x_edge = ap.shift_x - ap.a * np.sqrt(max(0.0, 1 - ((y - ap.shift_y) / ap.b) ** 2))
            vals.append(x - x_edge)
        per_qd[qd] = float(min(vals) * 1e3)
    qd_min = min(per_qd, key=per_qd.get)
    return dict(margin_mm=per_qd[qd_min], qd=qd_min, per_qd_mm=per_qd)


def compute_qd_margins(names, force=False):
    """QD margin per run, cached in outputs/qd_margins.json (one line set-up + twiss per run)."""
    cache = json.loads(QD_MARGINS.read_text()) if QD_MARGINS.exists() else {}
    for name in names:
        tag = file_tag(name)
        if tag in cache and not force:
            continue
        line, _ = prepare_line(name)
        cache[tag] = qd_margin(line)
        print(f"[{name}] QD margin (negative side) {cache[tag]['margin_mm']:.2f} mm at {cache[tag]['qd']}")
        QD_MARGINS.write_text(json.dumps(cache, indent=1))
    return cache


def run(name, args):
    t_start = time.time()
    line, orbit = prepare_line(name)
    env = line.env
    sc = getattr(args, "spacecharge", False)
    if not sc:
        install_tidp(line)

    tw = line.twiss(method="6d")
    rms_x, rms_y = bpm_rms(tw)
    print(f"[{name}] qx={tw.qx:.5f} qy={tw.qy:.5f} xi=({tw.dqx / tw.qx:.3f}, {tw.dqy / tw.qy:.3f}) "
          f"c_minus={tw.c_minus:.2e} orbit rms at BPMs x/y = {rms_x:.2f}/{rms_y:.2f} mm")

    part = xp.generate_matched_gaussian_bunch(nemitt_x=NEMITT_X, nemitt_y=NEMITT_Y, sigma_z=SIGMA_Z,
                                              num_particles=args.num_particles, line=line)
    tw_sc = None
    if sc:                                  # bunch matched without space charge, then the lenses
        install_frozen_spacecharge(line)
        tw_sc = line.twiss(method="6d")         # frozen lenses: core tunes
        print(f"[{name}] with space charge (core): qx={tw_sc.qx:.5f} qy={tw_sc.qy:.5f}")
        if args.sc_model == "quasi-frozen":
            xf.replace_spacecharge_with_quasi_frozen(line, update_mean_x_on_track=True,
                                                     update_mean_y_on_track=True,
                                                     update_sigma_x_on_track=True,
                                                     update_sigma_y_on_track=True)

    dqx_per_turn = args.dqx / args.num_turns
    t_rev = line.twiss4d().t_rev0
    env["qh_setvalue"] = QX + dqx_per_turn * env.ref["t_turn_s"] / t_rev
    line.enable_time_dependent_vars = True

    line.discard_tracker()
    line.build_tracker(_context=xo.ContextCpu(omp_num_threads=args.threads))
    sc_history = None
    if not sc:
        line.xcoll.scattering.enable()
        line.track(particles=part, num_turns=args.num_turns, with_progress=args.num_turns // 10)
        line.xcoll.scattering.disable()
    elif not args.sc_update:
        line.track(particles=part, num_turns=args.num_turns, with_progress=args.num_turns // 10)
    else:                                   # chunks; lens intensity scaled to the surviving fraction
        n0 = int((np.asarray(part.state) > 0).sum())
        sc_history = dict(turn=[], alive_fraction=[], intensity=[])
        done = 0
        while done < args.num_turns:
            n = min(args.sc_update, args.num_turns - done)
            line.track(particles=part, num_turns=n)
            done += n
            frac = float((np.asarray(part.state) > 0).sum() / n0)
            set_spacecharge_intensity(line, SC_INTENSITY * frac)
            for k, v in zip(sc_history, (done, frac, SC_INTENSITY * frac)):
                sc_history[k].append(v)
            if done % (10 * args.sc_update) == 0 or done == args.num_turns:
                print(f"[{name}] turn {done}/{args.num_turns}: alive {frac:.1%} "
                      f"({(time.time() - t_start) / 60:.1f} min)", flush=True)

    state = np.asarray(part.state)
    keep = state != -999999
    out = dict(
        orbit=name, label=orbit["label"] if orbit else "No orbit", quad_roll=QUAD_ROLL,
        qx_start=QX, qy=QY, xi_x=XI_X, xi_y=XI_Y, dqx_per_turn=dqx_per_turn,
        num_turns=args.num_turns, num_particles=int(keep.sum()),
        nemitt_x=NEMITT_X, nemitt_y=NEMITT_Y, sigma_z=SIGMA_Z,
        tidp_ap_tot=None if sc else TIDP_AP_TOT, tidp_block_mvt=None if sc else TIDP_BLOCK_MVT,
        spacecharge=dict(model=args.sc_model, update_turns=args.sc_update, history=sc_history,
                         intensity=SC_INTENSITY, nemitt_x=SC_NEMITT_X,
                         nemitt_y=SC_NEMITT_Y, sigma_z=SC_SIGMA_Z, num_interactions=SC_NUM_INTERACTIONS,
                         qx_core=float(tw_sc.qx), qy_core=float(tw_sc.qy)) if sc else None,
        twiss=dict(qx=float(tw.qx), qy=float(tw.qy), dqx=float(tw.dqx), dqy=float(tw.dqy),
                   c_minus=float(tw.c_minus), t_rev0=float(t_rev)),
        orbit_rms_x_mm=rms_x, orbit_rms_y_mm=rms_y,
        knobs={k: float(env[k]) for k in ("kqf0", "kqd0", "qph_setvalue", "qpv_setvalue")},
        at_turn=np.asarray(part.at_turn)[keep].astype(int).tolist(),
        state=state[keep].astype(int).tolist(),
        delta=np.asarray(part.delta)[keep].tolist(),
        run_time_s=time.time() - t_start,
    )
    path = OUT / f"death_turns_{file_tag(name)}.json"
    path.write_text(json.dumps(out))
    n_lost = int((state[keep] <= 0).sum())
    print(f"[{name}] lost {n_lost}/{keep.sum()} in {out['run_time_s'] / 60:.1f} min -> {path.name}")


def file_tag(name):
    return "no_orbit" if name == NO_ORBIT else name


# ---------------------------------------------------------------- losses and plots
def loss_from_file(path):
    """Loss table from a death_turns file. Older files (notebook) may only have at_turn and
    dqx_per_turn: then lost = at_turn < num_turns (a loss in the very last turn is not seen)."""
    d = json.loads(Path(path).read_text())
    at_turn = np.asarray(d["at_turn"], dtype=int)
    num_turns = d.get("num_turns", int(at_turn.max()))
    lost = np.asarray(d["state"]) <= 0 if "state" in d else at_turn < num_turns
    turns = np.arange(num_turns + 1)
    qx_turn = d.get("qx_start", QX) + d["dqx_per_turn"] * turns
    qy_turn = np.full_like(qx_turn, d.get("qy", QY))
    n_lost = np.bincount(np.clip(at_turn[lost], 0, num_turns), minlength=num_turns + 1)
    n_tot = d.get("num_particles", len(at_turn))
    rms = (d.get("orbit_rms_x_mm"), d.get("orbit_rms_y_mm"))
    return dict(
        name=Path(path).stem.removeprefix("death_turns_"), label=d.get("label", "No orbit"), rms=rms,
        num_particles=n_tot, turns=turns, qx_turn=qx_turn, qy_turn=qy_turn,
        lost_fraction=np.cumsum(n_lost) / n_tot,
        at_turn=at_turn[lost], qx_loss=qx_turn[at_turn[lost]], qy_loss=qy_turn[at_turn[lost]],
        delta_loss=np.asarray(d["delta"])[lost] if "delta" in d else None,
        legacy="state" not in d,
    )


def legend_label(loss):
    rx, ry = loss["rms"]
    rms = f"rms x/y {rx:.2f}/{ry:.2f} mm" if rx is not None else "rms n/a"
    return f"{loss['label']} ({rms})"


def plot_tune_diagram(loss, fname, half_range=0.4, max_order=3):
    td = TuneDiagram(qx0=QX, qy0=QY, half_range=half_range, max_order=max_order, skew=True)
    fig, ax = td.plot(figsize=(8, 7), show_working_point=True)
    path, = ax.plot(loss["qx_turn"], loss["qy_turn"], color="tab:blue", lw=2, label="Tune path (knobs)")
    color = loss["delta_loss"] * 1e3 if loss["delta_loss"] is not None else "tab:red"
    sc = ax.scatter(loss["qx_loss"], loss["qy_loss"], c=color, cmap="viridis", s=18, alpha=0.75, zorder=6,
                    label=f"Lost ({len(loss['at_turn'])})")
    td.finalize(ax, extra_handles=[path, sc])
    if loss["delta_loss"] is not None:
        fig.colorbar(sc, ax=ax, pad=0.02).set_label(r"$\delta$ at loss [$10^{-3}$]", fontsize=16)
    ax.set_title(legend_label(loss), fontsize=12)
    fig.tight_layout()
    fig.savefig(fname, dpi=150)
    plt.close(fig)


def plot_lost_vs_qx(loss, fname, bin_width=2e-3):
    fig, axs = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    axs[0].plot(loss["qx_turn"], loss["lost_fraction"], color="tab:red", lw=2)
    axs[0].set_ylabel(r"$N_\mathrm{lost} / N_\mathrm{tot}$ (cumulative)", fontsize=16)
    qx = loss["qx_turn"]
    edges = np.arange(qx.min(), qx.max() + bin_width, bin_width)
    counts, _ = np.histogram(loss["qx_loss"], bins=edges)
    axs[1].bar(edges[:-1], counts / loss["num_particles"], width=bin_width, align="edge", color="tab:red", alpha=0.7)
    axs[1].set_ylabel(rf"$N_\mathrm{{lost}} / N_\mathrm{{tot}}$ per $\Delta Q_x$={bin_width:g}", fontsize=16)
    axs[1].set_xlabel(r"$Q_x$ (qh_setvalue)", fontsize=16)
    for ax in axs:
        ax.axvline(20.0, color="k", ls="--", lw=1)
        ax.grid(alpha=0.3)
        ax.tick_params(labelsize=14)
    axs[0].set_title(legend_label(loss), fontsize=12)
    fig.tight_layout()
    fig.savefig(fname, dpi=150)
    plt.close(fig)


def _overview_axes(ax):
    ax.axvline(20.0, color="k", ls=":", lw=1)
    ax.set_xlabel(r"$Q_x$ (qh_setvalue)", fontsize=16)
    ax.set_ylabel(r"$N_\mathrm{lost} / N_\mathrm{tot}$ (cumulative)", fontsize=16)
    ax.tick_params(labelsize=14)
    ax.grid(alpha=0.3)


def plot_overview_by_name(losses, fname):
    """Cumulative lost fraction vs Qx, one colour per run, legend = name of the orbit only."""
    fig, ax = plt.subplots(figsize=(10, 6.5))
    colors = plt.get_cmap("tab20")(np.linspace(0, 1, 20))
    for i, loss in enumerate(losses):
        ls = "--" if loss["name"].startswith("no_orbit") else "-"
        ax.plot(loss["qx_turn"], loss["lost_fraction"], ls=ls, lw=1.8, color=colors[(2 * i) % 20 + (2 * i) // 20],
                label=loss["label"] + (" [notebook]" if loss["legacy"] else ""))
    _overview_axes(ax)
    ax.legend(fontsize=11, loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=True)
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_overview_by_value(losses, fname, values, cbar_label, legend_title, fmt="{:.2f} mm", reverse=False):
    """Cumulative lost fraction vs Qx, runs sorted by one value per run ({name: value}) and coloured with it
    (plasma, no pale yellow end); legend outside. Runs without a value are left out."""
    runs = sorted([l for l in losses if values.get(l["name"]) is not None], key=lambda l: values[l["name"]],
                  reverse=reverse)
    vals = np.array([values[l["name"]] for l in runs])
    norm = matplotlib.colors.Normalize(vmin=vals.min(), vmax=vals.max())
    cmap = matplotlib.colors.ListedColormap(plt.get_cmap("plasma")(np.linspace(0, 0.9, 256)))
    fig, ax = plt.subplots(figsize=(10, 6.5))
    for loss, v in zip(runs, vals):
        ls = "--" if loss["name"].startswith("no_orbit") else "-"
        ax.plot(loss["qx_turn"], loss["lost_fraction"], ls=ls, lw=1.8, color=cmap(norm(v)),
                label=f"{loss['label']} ({fmt.format(v)})")
    _overview_axes(ax)
    cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, pad=0.02)
    cb.set_label(cbar_label, fontsize=16)
    cb.ax.tick_params(labelsize=14)
    ax.legend(fontsize=11, loc="center left", bbox_to_anchor=(1.22, 0.5), frameon=True,
              title=legend_title, title_fontsize=11)
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_overview_by_rms(losses, fname, plane):
    idx = 0 if plane == "x" else 1
    plot_overview_by_value(losses, fname, {l["name"]: l["rms"][idx] for l in losses},
                           rf"orbit rms {plane} at the BPMs [mm]", f"sorted by rms {plane}")


def plot_overview_by_qd_margin(losses, fname, margins):
    """Coloured by the smallest distance orbit - negative aperture edge at the 24 bottleneck QDs."""
    values = {name: m["margin_mm"] for name, m in margins.items()}
    qds = {name: m["qd"] for name, m in margins.items()}
    plot_overview_by_value(losses, fname, values, "min. distance to the QD aperture, x < 0 [mm]",
                           "sorted by QD margin (x < 0), smallest first", fmt="{:.1f} mm")
    return qds


def make_plots():
    PLOTS.mkdir(parents=True, exist_ok=True)
    order = ["no_orbit_notebook", "no_orbit"] + O.list_orbits()
    files = {p.stem.removeprefix("death_turns_"): p for p in OUT.glob("death_turns_*.json")}
    losses = [loss_from_file(files[n]) for n in order if n in files]
    for loss in losses:
        plot_tune_diagram(loss, PLOTS / f"{loss['name']}_tune_diagram.png")
        plot_lost_vs_qx(loss, PLOTS / f"{loss['name']}_lost_vs_qx.png")
        print(f"{loss['name']:22s} lost {loss['lost_fraction'][-1]:6.1%}  {legend_label(loss)}")
    if losses:
        plot_overview_by_name(losses, PLOTS / "overview_by_name.png")
        plot_overview_by_rms(losses, PLOTS / "overview_by_rms_x.png", "x")
        plot_overview_by_rms(losses, PLOTS / "overview_by_rms_y.png", "y")
        if QD_MARGINS.exists():
            plot_overview_by_qd_margin(losses, PLOTS / "overview_by_qd_margin.png", json.loads(QD_MARGINS.read_text()))
        else:
            print("no outputs/qd_margins.json: run with --qd-margins for the QD-margin overview")
    print(f"plots in {PLOTS}")


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--orbits", nargs="*", default=None,
                    help=f"orbit names (default: '{NO_ORBIT}' = no orbit, then all saved orbits)")
    ap.add_argument("--plots-only", action="store_true")
    ap.add_argument("--qd-margins", action="store_true",
                    help="compute the QD margins (negative side) of every run (cached in outputs/qd_margins.json), "
                         "then only the plots")
    ap.add_argument("--force", action="store_true", help="redo orbits whose death_turns file exists")
    ap.add_argument("--num-particles", type=int, default=NUM_PARTICLES)
    ap.add_argument("--num-turns", type=int, default=NUM_TURNS)
    ap.add_argument("--dqx", type=float, default=DQX_TOTAL, help="Qx change over the whole sweep")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--spacecharge", action="store_true",
                    help="frozen space charge, no TIDP; outputs in archive_sc/outputs_sc/")
    ap.add_argument("--sc-model", choices=["frozen", "quasi-frozen"], default="frozen")
    ap.add_argument("--sc-update", type=int, default=0,
                    help="every N turns, scale the lens intensity to the surviving fraction (0: never)")
    args = ap.parse_args()
    if args.spacecharge:
        global OUT, PLOTS
        OUT = sc_out_dir(args.sc_model, args.sc_update)
        PLOTS = OUT / "plots"

    OUT.mkdir(exist_ok=True)
    if args.qd_margins:
        names = args.orbits if args.orbits is not None else [NO_ORBIT] + O.list_orbits()
        compute_qd_margins(names, force=args.force)
    elif not args.plots_only:
        names = args.orbits if args.orbits is not None else [NO_ORBIT] + O.list_orbits()
        for name in names:
            if (OUT / f"death_turns_{file_tag(name)}.json").exists() and not args.force:
                print(f"[{name}] done already, skipped (--force to redo)")
                continue
            run(name, args)
    make_plots()


if __name__ == "__main__":
    main()
