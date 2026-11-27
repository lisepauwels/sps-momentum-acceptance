"""
plot_tune_diagram_with_deaths.py
=================================
Plot one tune diagram (up to 4th order, incl. skew) per (octupole setting,
seed), with death-turn-derived intensity loss overlaid and the machine
working point (WPA: Qx=20.13, Qy=20.18) marked.

For each seed, reads `death_turns.json` + `run_config.json` from the
matching results directory (both DPneg and DPpos planes, produced by
`rf_sweep.py` / `run_rf_sweep_seeds.sh` / `run_rf_sweep_octupole_sets.sh`),
converts each particle's death turn into a momentum offset delta via the
RF-sweep slip-factor relation, and maps delta -> (Qx, Qy) through that
seed's OWN tune map (built by `generate_coupling_sweep_map.py`, which
reflects that seed's quadrupole-shift orbit distortion).

Output: one PDF per seed, under tune_diagrams/<setting>/seed<N>_tune_diagram.pdf

Usage
-----
    python plot_tune_diagram_with_deaths.py --setting all
    python plot_tune_diagram_with_deaths.py --setting baseline
    python plot_tune_diagram_with_deaths.py --setting flattening_nl_chroma
    python plot_tune_diagram_with_deaths.py --setting q2_zero
    python plot_tune_diagram_with_deaths.py --setting baseline --seed 1
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "helper_functions" / "tune_diagram_helpers"))

from tune_diagram import TuneDiagram, TuneMap

MAP_ROOT = THIS_DIR / "maps_tests"
OUTPUT_DIR = THIS_DIR / "tune_diagrams"

# results_sweeps_baseline was generated with rf_sweep.py's default
# octupole-setting ("default"), so it maps to the "default" maps_tests/ case.
SETTINGS = {
    "baseline": {
        "results_dir": THIS_DIR / "results_sweeps_baseline",
        "map_setting": "default",
    },
    "flattening_nl_chroma": {
        "results_dir": THIS_DIR / "results_sweeps_octupoles" / "flattening_nl_chroma",
        "map_setting": "flattening_nl_chroma",
    },
    "q2_zero": {
        "results_dir": THIS_DIR / "results_sweeps_octupoles" / "q2_zero",
        "map_setting": "q2_zero",
    },
}

MAX_ORDER = 4


def df_to_delta(df_hz):
    """
    RF-frequency deviation -> momentum offset via the linear slip factor
    (eta from SPS transition gamma_tr=17.95, injection gamma0=27.643).

    Sign validated empirically against this line's DPneg/DPpos convention
    (rf_sweep.py sets sweep_per_turn > 0 for DPneg, < 0 for DPpos): this
    formula gives delta < 0 for DPneg data and delta > 0 for DPpos data,
    as the names promise.
    """
    sps_gtr = 17.95
    sps_g0 = 27.643
    f0 = 200e6
    eta = 1 / sps_gtr**2 - 1 / sps_g0**2
    return -np.asarray(df_hz) / (f0 * eta)


def extract_seed(path: Path) -> int | None:
    m = re.search(r"seed(\d+)", path.name)
    return int(m.group(1)) if m else None


def tune_map_filename(qx: float, qy: float, xi_x: float, xi_y: float) -> str:
    return f"tune_map_Qx{qx:.3f}_Qy{qy:.3f}_xix{xi_x:.3f}_xiy{xi_y:.3f}.npz"


def load_case(case_dir: Path) -> dict | None:
    death_file = case_dir / "death_turns.json"
    cfg_file = case_dir / "run_config.json"
    if not death_file.exists() or not cfg_file.exists():
        return None

    death = json.loads(death_file.read_text())
    cfg = json.loads(cfg_file.read_text())

    at_turn = np.asarray(death["at_turn"], dtype=int)
    num_particles = int(cfg["num_particles"])
    num_turns = int(cfg["num_turns"])
    sweep_per_turn = float(cfg["sweep_per_turn"])

    turns = np.arange(num_turns + 1)
    delta = df_to_delta(sweep_per_turn * turns)
    intensity = np.array([(at_turn >= t).sum() / num_particles for t in turns], dtype=float)

    order = np.argsort(delta)
    return {
        "seed": int(cfg["seed"]),
        "plane": str(cfg["plane"]),
        "delta": delta[order],
        "intensity": intensity[order],
        "cfg": cfg,
    }


def combine_planes(seed_dict: dict) -> dict | None:
    xs, ys = [], []
    for plane in ("DPneg", "DPpos"):
        if plane in seed_dict:
            xs.append(seed_dict[plane]["delta"])
            ys.append(seed_dict[plane]["intensity"])
    if not xs:
        return None

    delta = np.concatenate(xs)
    intensity = np.concatenate(ys)
    order = np.argsort(delta)
    delta, intensity = delta[order], intensity[order]
    uniq, idx = np.unique(delta, return_index=True)
    return {"delta": uniq, "intensity": intensity[idx]}


def load_seed_curves(results_dir: Path) -> tuple[dict, dict | None]:
    data_by_seed: dict[int, dict] = {}
    first_cfg = None

    for case_dir in sorted(results_dir.glob("*_seed*")):
        if not case_dir.is_dir():
            continue
        seed = extract_seed(case_dir)
        if seed is None:
            continue
        case = load_case(case_dir)
        if case is None:
            continue
        if first_cfg is None:
            first_cfg = case["cfg"]
        data_by_seed.setdefault(seed, {})
        data_by_seed[seed][case["plane"]] = case

    combined_curves = {}
    for seed, seed_dict in data_by_seed.items():
        combined = combine_planes(seed_dict)
        if combined is not None:
            combined_curves[seed] = combined
    return combined_curves, first_cfg


def plot_seed(setting_name: str, seed: int, combined_curves: dict, cfg: dict) -> Path:
    map_setting: str = SETTINGS[setting_name]["map_setting"]
    curve = combined_curves[seed]

    qx = float(cfg["qx"])
    qy = float(cfg["qy"])
    xi_x = float(cfg["xi_x"])
    xi_y = float(cfg["xi_y"])
    fname = tune_map_filename(qx, qy, xi_x, xi_y)

    map_path = MAP_ROOT / f"oct_{map_setting}_seed{seed}" / fname
    if not map_path.exists():
        raise FileNotFoundError(
            f"Missing tune map for seed {seed}: {map_path}. "
            "Run generate_coupling_sweep_map.py for this seed/setting first."
        )
    tm = TuneMap.load(str(map_path))

    # Death-turn delta ranges run far past the aperture-limited delta range
    # the tune map is valid over (particles are long dead by then, at ~0%
    # surviving) -- extrapolating the map's cubic spline that far out of
    # domain gives physically nonsensical (Qx, Qy). Clip before evaluating.
    d_clipped = np.clip(curve["delta"], tm.delta_min, tm.delta_max)
    qx_arr, qy_arr = tm(d_clipped, extrapolate=True)
    intensity = np.interp(d_clipped, curve["delta"], curve["intensity"])

    td = TuneDiagram(qx0=qx, qy0=qy, half_range=0.35, max_order=MAX_ORDER, skew=True)
    fig, ax = plt.subplots(figsize=(9, 9))
    td.plot(ax=ax, show_working_point=True)  # WPA: (Qx, Qy) = (20.13, 20.18)

    sc = ax.scatter(
        qx_arr, qy_arr,
        c=intensity, cmap="RdYlGn", norm=Normalize(vmin=0, vmax=1),
        s=35, zorder=3,
    )

    ax.set_aspect("equal")
    td.finalize(ax, xlabel=r"$Q_x$", ylabel=r"$Q_y$")
    ax.set_title(
        f"{setting_name}  |  seed {seed}  |  Qx={qx:.3f} Qy={qy:.3f}  "
        rf"$\xi_x$={xi_x:.3f} $\xi_y$={xi_y:.3f}",
        fontsize=12,
    )

    cbar = fig.colorbar(sc, ax=ax, pad=0.02)
    cbar.set_label("Surviving fraction", fontsize=14)

    out_dir = OUTPUT_DIR / setting_name
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"seed{seed}_tune_diagram.pdf"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {out_path}")
    return out_path


def plot_setting(setting_name: str, seed: int | None = None) -> list[Path]:
    spec = SETTINGS[setting_name]
    combined_curves, first_cfg = load_seed_curves(spec["results_dir"])
    if not combined_curves:
        raise RuntimeError(f"No death-turn data found under {spec['results_dir']}")

    seeds = [seed] if seed is not None else sorted(combined_curves)
    out_paths = []
    for s in seeds:
        if s not in combined_curves:
            print(f"  [skip] no death-turn data for {setting_name} seed {s}")
            continue
        out_paths.append(plot_seed(setting_name, s, combined_curves, first_cfg))
    return out_paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setting", choices=(*SETTINGS, "all"), default="all")
    parser.add_argument(
        "--seed", type=int, default=None,
        help="Only this seed; default plots every seed found for the setting.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = list(SETTINGS) if args.setting == "all" else [args.setting]
    for setting in settings:
        plot_setting(setting, seed=args.seed)


if __name__ == "__main__":
    main()
