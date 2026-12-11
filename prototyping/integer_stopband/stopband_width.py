"""
Integer stopband of each orbit, from twisses (no RDTs): g, the half-width of the stopband Q_x = 20
(2 Q_x = 40), with every source of normal gradient error w.r.t. the design line.

Reference: the design line (no errors, no orbit, no rolls; RF; matched to 20.13/20.18, xi 0.505/0.300),
twiss 4d at delta = 0 -> beta_x, beta_y, mu_x at every element.
Machine: the line of the tracking (May 2026 errors, orbit + quad rolls qr2, matched) -> closed orbit x.
Gradient error at element j, w.r.t. the design (x_rel = x - shift_x of the element):
    sextupoles      k2L x_rel                     (minus the design's own k2L x_design)
    dipole b3       k2L x_rel                     (mba/mbb slices; their b3 is an error, absent in the design)
    quad gradients  k1L - k1L_design              (the tune match: kqf0/kqd0 differ per orbit)
    quad b4         k3L x_rel^2 / 2
    dipole b5       k4L x_rel^3 / 6
    G_source = sum_j beta_x,j dk1L_j exp(i [2 mu_j - (2 Q_x0 - 40) theta_j])     theta_j = 2 pi s_j / C
    g = |sum of the G_source| / (4 pi), and g_<source> = |G_source| / (4 pi) for each source alone.
    dQx = +1/(4 pi) sum_j beta_x,j dk1L_j,  dQy = -1/(4 pi) sum_j beta_y,j dk1L_j (all sources): ~0 since
    every line is matched to 20.13/20.18 (the match cancels the average shift, not g).
The dipole x_rel is the twiss x (the sagitta shift of the dipoles, rbend_shift, is not subtracted).
Only the horizontal orbit: the vertical orbit gives skew gradients (coupling).

Check of the formula for the average tune shift (orbit vs no orbit, before the match): the orbit line
with the knobs of the no-orbit line; its twiss tune - 20.13 = dQ_avg (sextupoles, dipole b3) + the
coupling term (sqrt(dQ^2 + |C-|^2) - dQ) / 2 with dQ = |Q_x - Q_y| (Q_x down, Q_y up).

    python stopband_width.py            # all orbits -> outputs/stopband_width.json + plots/stopband_width.png
    python stopband_width.py --plots-only
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import xtrack as xt  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import orbits as O  # noqa: E402
import run_stopband_sweep as R  # noqa: E402

OUT = R.OUT / "stopband_width.json"
KNOBS = ("kqf0", "kqd0", "qph_setvalue", "qpv_setvalue")
P = 40                                       # resonance harmonic: 2 Q_x = 40


def unmatched_line(name, knobs):
    """Line of run_stopband_sweep.prepare_line up to the orbit, with given knobs instead of the match."""
    line = xt.load(R.LINE_PATH)
    for cav in line.get_table().rows.match(element_type="Cavity").name:
        line[cav].frequency, line[cav].lag, line[cav].voltage = 200e6, 180, 0
    line["actcse.31632"].voltage = 3.0e6
    R.install_new_model_errors(line)
    R.install_orbit(line, name)
    for k, v in knobs.items():
        line.env[k] = v
    return line


def sextupole_strengths(line):
    tt = line.get_table(attr=True)
    m = np.abs(np.asarray(tt.k2l, dtype=float)) > 0
    return dict(zip(np.asarray(tt.name)[m], np.asarray(tt.k2l, dtype=float)[m]))


def at(tw, names):
    idx = {n: i for i, n in enumerate(tw.name)}
    return np.array([idx[n] for n in names])


SOURCES = ("sextupoles", "dipole b3", "quad gradients", "quad b4", "dipole b5")


def design_line():
    import twiss_tune_scan as T
    return T.prepare_line(T.IDEAL)


def gradient_errors(line, tw, design_tt, design_tw):
    """{source: (element names, dk1L)} w.r.t. the design line, at the closed orbit of `tw`."""
    tt = line.get_table(attr=True)
    names = np.asarray(tt.name)
    et = np.asarray(tt.element_type)
    col = {c: np.asarray(tt[c], dtype=float) for c in ("k1l", "k2l", "k3l", "k4l")}
    i_tw = at(tw, names)
    ed = line.element_dict
    sx = np.zeros(len(names))
    for k in np.flatnonzero(np.isin(et, ["Quadrupole", "ThickSliceQuadrupole", "Sextupole"])):
        sx[k] = float(getattr(ed[names[k]], "shift_x", 0.0) or 0.0)
    x = tw.x[i_tw] - sx
    d_idx = {n: i for i, n in enumerate(np.asarray(design_tt.name))}
    d_k1 = np.asarray(design_tt.k1l, dtype=float)
    d_k2 = np.asarray(design_tt.k2l, dtype=float)
    d_x = design_tw.x[at(design_tw, names)]
    j = np.array([d_idx.get(n, -1) for n in names])
    k1_d = np.where(j >= 0, d_k1[j], 0.0)
    k2_d = np.where(j >= 0, d_k2[j], 0.0)
    sext = np.isin(et, ["Sextupole", "ThickSliceSextupole"])
    bend = et == "ThickSliceRBend"
    quad = np.isin(et, ["Quadrupole", "ThickSliceQuadrupole"])
    dk = {"sextupoles": np.where(sext, col["k2l"] * x - k2_d * d_x, 0.0),
          "dipole b3": np.where(bend, col["k2l"] * x, 0.0),
          "quad gradients": np.where(quad, col["k1l"] - k1_d, 0.0),
          "quad b4": np.where(quad, col["k3l"] * x ** 2 / 2, 0.0),
          "dipole b5": np.where(bend, col["k4l"] * x ** 3 / 6, 0.0)}
    return {k: (names[v != 0], v[v != 0]) for k, v in dk.items()}


def stopband(errors, tw_d):
    """g, G per source, dQx, dQy (design optics)."""
    q0, circ = float(tw_d.qx), float(tw_d.s[-1])
    out = {}
    g_tot, dqx, dqy = 0j, 0.0, 0.0
    for src, (names, dk1l) in errors.items():
        i = at(tw_d, names)
        if not len(i):
            out[src] = 0.0
            continue
        bx, by = tw_d.betx[i], tw_d.bety[i]
        ph = 2 * (2 * np.pi * tw_d.mux[i]) - (2 * q0 - P) * 2 * np.pi * tw_d.s[i] / circ
        G = np.sum(bx * dk1l * np.exp(1j * ph))
        out[src] = float(abs(G) / (4 * np.pi))
        g_tot += G
        dqx += np.sum(bx * dk1l) / (4 * np.pi)
        dqy -= np.sum(by * dk1l) / (4 * np.pi)
    return dict(g=float(abs(g_tot) / (4 * np.pi)), g_by_source=out, dqx=float(dqx), dqy=float(dqy))


def compute_all_sources(names):
    dl = design_line()
    design_tt, design_tw = dl.get_table(attr=True), dl.twiss4d()
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    for name in [R.NO_ORBIT] + list(names):
        line, orbit = R.prepare_line(name)
        tw = line.twiss4d()
        r = stopband(gradient_errors(line, tw, design_tt, design_tw), design_tw)
        tag = R.file_tag(name)
        res.setdefault(tag, {})["label"] = orbit["label"] if orbit else "No orbit"
        res[tag]["all_sources"] = r
        print(f"{name:22s} g = {r['g']:.2e}  by source: "
              + ", ".join(f"{k} {v:.1e}" for k, v in r["g_by_source"].items())
              + f"   dQx {r['dqx']:+.1e} dQy {r['dqy']:+.1e}", flush=True)
    OUT.write_text(json.dumps(res, indent=1))
    return res


def compute(names):
    ref_line, _ = R.prepare_line(R.NO_ORBIT)
    ref_knobs = {k: float(ref_line.env[k]) for k in KNOBS}
    tw_ref = ref_line.twiss4d()
    q0, circ = float(tw_ref.qx), float(tw_ref.s[-1])
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    for name in names:
        line, orbit = R.prepare_line(name)
        k2l = sextupole_strengths(line)            # with this orbit's matched chroma knobs
        el = np.array(list(k2l))
        k2 = np.array([k2l[n] for n in el])
        tw = line.twiss4d()
        i_ref, i_orb = at(tw_ref, el), at(tw, el)
        dx = tw.x[i_orb] - tw_ref.x[i_ref]
        dk1l = k2 * dx
        bx, by = tw_ref.betx[i_ref], tw_ref.bety[i_ref]
        mu = 2 * np.pi * tw_ref.mux[i_ref]
        theta = 2 * np.pi * tw_ref.s[i_ref] / circ
        g = abs(np.sum(bx * dk1l * np.exp(1j * (2 * mu - (2 * q0 - P) * theta)))) / (4 * np.pi)
        g_naive = abs(np.sum(bx * dk1l * np.exp(2j * mu))) / (4 * np.pi)
        dqx = np.sum(bx * dk1l) / (4 * np.pi)
        dqy = -np.sum(by * dk1l) / (4 * np.pi)
        # check: the orbit with the reference knobs (no re-match)
        tw_u = unmatched_line(name, ref_knobs).twiss4d()
        dq0 = abs(tw_ref.qy - tw_ref.qx)
        c_u, c_ref = float(tw_u.c_minus), float(tw_ref.c_minus)
        dq_coupling = ((np.sqrt(dq0 ** 2 + c_u ** 2) - dq0) - (np.sqrt(dq0 ** 2 + c_ref ** 2) - dq0)) / 2
        res.setdefault(R.file_tag(name), {})["orbit_vs_no_orbit"] = dict(
            label=orbit["label"] if orbit else "No orbit", g=float(g), g_naive=float(g_naive),
            dqx_avg=float(dqx), dqy_avg=float(dqy), c_minus_unmatched=c_u, dq_coupling=float(dq_coupling),
            dqx_predicted=float(dqx - dq_coupling), dqy_predicted=float(dqy + dq_coupling),
            dqx_twiss_unmatched=float(tw_u.qx - tw_ref.qx), dqy_twiss_unmatched=float(tw_u.qy - tw_ref.qy),
            dx_rms_sext_mm=float(np.sqrt(np.mean(dx ** 2)) * 1e3), n_elements=int(len(el)),
            match_dkqf0=float(line.env["kqf0"] - ref_knobs["kqf0"]),
            match_dkqd0=float(line.env["kqd0"] - ref_knobs["kqd0"]))
        r = res[R.file_tag(name)]["orbit_vs_no_orbit"]
        print(f"{name:22s} g = {r['g']:.2e} (naive {r['g_naive']:.2e})  "
              f"dQx: sext {r['dqx_avg']:+.2e} + coupl {-dq_coupling:+.2e} = {r['dqx_predicted']:+.2e} "
              f"(twiss {r['dqx_twiss_unmatched']:+.2e})  dQy: {r['dqy_avg']:+.2e} + {dq_coupling:+.2e} = "
              f"{r['dqy_predicted']:+.2e} (twiss {r['dqy_twiss_unmatched']:+.2e})  |C-| {c_u:.1e}", flush=True)
    OUT.write_text(json.dumps(res, indent=1))
    return res


# ---------------------------------------------------------------- plots
def loss_metrics():
    """First loss and lost fraction per run (outputs/death_turns_*.json), knob value where the twiss
    scan lost the closed orbit (outputs_twiss_scan/summary.json)."""
    out = {}
    scan = HERE / "outputs_twiss_scan" / "summary.json"
    scan = json.loads(scan.read_text()) if scan.exists() else {}
    for p in R.OUT.glob("death_turns_*.json"):
        tag = p.stem.removeprefix("death_turns_")
        if tag == "no_orbit_notebook":
            continue
        loss = R.loss_from_file(p)
        q = np.sort(loss["qx_loss"])[::-1]
        out[tag] = dict(first=float(q[0]) if len(q) else np.nan, half=float(q[len(q) // 2]) if len(q) else np.nan,
                        lost=float(loss["lost_fraction"][-1]),
                        last_twiss=scan[tag][-1]["qx_knob"] if tag in scan else np.nan)
    return out


def plot(res, fname):
    """One point per run: g (all sources) against the knob value of the first loss in tracking."""
    lm = loss_metrics()
    tags = sorted([t for t in res if "all_sources" in res[t] and t in lm], key=lambda t: res[t]["all_sources"]["g"])
    g = np.array([res[t]["all_sources"]["g"] for t in tags])
    first = np.array([lm[t]["first"] for t in tags])
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = plt.cm.tab20(np.linspace(0, 1, 20))
    for k, t in enumerate(tags):
        ax.scatter(g[k] * 1e3, first[k], s=90, color=colors[k % 20], edgecolor="k", zorder=3,
                   marker="s" if t == "no_orbit" else "o",
                   label=f"{res[t]['label']}  (g = {g[k] * 1e3:.2f}e-3, {lm[t]['lost']:.0%} lost)")
    gmax = g.max() * 1e3 * 1.1
    ax.plot([0, gmax], [20, 20 + gmax * 1e-3], "k--", lw=1.2, label="20 + g (edge of the stopband)")
    ax.set_xlim(0, gmax)
    ax.set_xlabel(r"stopband half-width $g$ [$10^{-3}$]", fontsize=15)
    ax.set_ylabel(r"$Q_x$ (knob) at the first loss", fontsize=15)
    ax.tick_params(labelsize=13)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=10, loc="upper left", bbox_to_anchor=(1.01, 1), title="run (sorted by g)")
    ax.set_title("Where losses start vs the width of the integer stopband (all gradient errors)", fontsize=13)
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"plot: {fname}")
    print(f"{'run':22s} {'g':>8s} " + " ".join(f"{s_[:10]:>10s}" for s_ in SOURCES)
          + f" {'first loss':>10s} {'lost':>6s}")
    for t in tags:
        a = res[t]["all_sources"]
        print(f"{t:22s} {a['g']:8.2e} " + " ".join(f"{a['g_by_source'][s_]:10.1e}" for s_ in SOURCES)
              + f" {lm[t]['first']:10.4f} {lm[t]['lost']:6.1%}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--orbits", nargs="*", default=None)
    ap.add_argument("--plots-only", action="store_true")
    ap.add_argument("--check", action="store_true",
                    help="also the check of dQ_avg (orbit vs no orbit, sextupoles + coupling, unmatched lines)")
    args = ap.parse_args()
    names = args.orbits or O.list_orbits()
    if not args.plots_only:
        if args.check:
            compute(names)
        compute_all_sources(names)
    res = json.loads(OUT.read_text())
    plot(res, R.PLOTS / "stopband_width.png")


if __name__ == "__main__":
    main()
