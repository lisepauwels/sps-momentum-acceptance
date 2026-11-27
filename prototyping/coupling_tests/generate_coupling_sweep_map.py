"""
generate_coupling_sweep_map.py
===============================
Generate nonlinear-chromaticity sweep TuneMaps for the coupling_tests line,
with non-zero octupoles and/or quadrupole misalignments (orbit distortion)
on top of the usual bend/quad multipole error model.

Reuses `prepare_line` / `apply_octupole_setting` / `apply_orbit_seed` from
`rf_sweep.py` so the machine setup here always matches what the tracking
studies in this directory actually run. Maps go to `maps_tests/` (test-only,
gitignored like all *.npz — see repo .gitignore), separate from the
canonical `sps-chromaticity-maps/` and `prototyping/new_model_sweeps/maps/`.

Usage
-----
    # Octupoles only, no orbit distortion:
    python generate_coupling_sweep_map.py --octupole-setting flattening_nl_chroma

    # Octupoles + quad-shift orbit distortion for one seed:
    python generate_coupling_sweep_map.py --octupole-setting q2_zero --seed 1
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import xtrack as xt

REPO_ROOT = Path(__file__).resolve().parents[2]
THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))
sys.path.insert(0, str(REPO_ROOT / "helper_functions" / "tune_diagram_helpers"))
sys.path.insert(0, str(REPO_ROOT / "helper_functions"))

from aperture_table import build_aperture_table
from tune_diagram import SweepTrajectory
from rf_sweep import OCTUPOLE_SETTINGS, apply_octupole_setting, apply_orbit_seed, prepare_line

DEFAULT_LINE_PATH = THIS_DIR / "sps_with_aperture_inj_q20.json"
MAP_ROOT = THIS_DIR / "maps_tests"

DELTA_SCAN_MAX = 1e-2
DELTA_SCAN_NPTS = 20
TRAJ_STEP = 1e-3


def _jsonable(d: dict | None) -> dict | None:
    if d is None:
        return None
    return {k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in d.items()}


def build_map(
    qx: float,
    qy: float,
    xi_x: float,
    xi_y: float,
    octupole_setting: str = "default",
    seed: int | None = None,
    line_path: str = str(DEFAULT_LINE_PATH),
    target_rms_x: float = 2.5e-3,
    target_rms_y: float = 1.9e-3,
    orbit_iters: int = 8,
    force: bool = False,
) -> Path:
    """Build and save one TuneMap for this octupole/orbit configuration."""
    case_name = f"oct_{octupole_setting}" + (f"_seed{seed}" if seed is not None else "_noshift")
    out_dir = MAP_ROOT / case_name
    out_dir.mkdir(parents=True, exist_ok=True)
    fname = f"tune_map_Qx{qx:.3f}_Qy{qy:.3f}_xix{xi_x:.3f}_xiy{xi_y:.3f}.npz"
    out = out_dir / fname
    config_path = out_dir / f"{Path(fname).stem}_config.json"

    if out.exists() and not force:
        print(f"  Exists -> {out} (skipping)")
        return out

    print(f"\nBuilding {case_name}: Qx={qx:.3f} Qy={qy:.3f} xi_x={xi_x:.3f} xi_y={xi_y:.3f}")

    line_base = xt.load(line_path)
    tt_aper = build_aperture_table(line_base)

    line, env = prepare_line(line_path=line_path, xi_x=xi_x, xi_y=xi_y, qx=qx, qy=qy)
    octupole_values = apply_octupole_setting(env, octupole_setting)

    orbit_result = None
    if seed is not None:
        orbit_result = apply_orbit_seed(
            line=line,
            seed=seed,
            target_rms_x=target_rms_x,
            target_rms_y=target_rms_y,
            orbit_iters=orbit_iters,
        )

    delta_pos = SweepTrajectory.find_delta_limit(
        line, +1, tt_aper, max_delta_scan=DELTA_SCAN_MAX, n_scan_points=DELTA_SCAN_NPTS,
    )
    delta_neg = SweepTrajectory.find_delta_limit(
        line, -1, tt_aper, max_delta_scan=DELTA_SCAN_MAX, n_scan_points=DELTA_SCAN_NPTS,
    )
    print(f"  δ range: [{delta_neg:.4g}, {delta_pos:.4g}]")

    sweep = SweepTrajectory.from_twiss_scan(
        line, delta_range=(delta_neg, delta_pos), step=TRAJ_STEP, verbose=False,
    )
    tm = sweep.build_map()
    tm.save(str(out))
    print(f"  Saved -> {out}")

    run_config = {
        "qx": qx,
        "qy": qy,
        "xi_x": xi_x,
        "xi_y": xi_y,
        "octupole_setting": octupole_setting,
        "octupole_values": _jsonable(octupole_values),
        "seed": seed,
        "orbit_result": _jsonable(orbit_result),
        "delta_neg": float(delta_neg),
        "delta_pos": float(delta_pos),
        "line_path": str(Path(line_path).resolve()),
    }
    with config_path.open("w", encoding="utf-8") as fid:
        json.dump(run_config, fid, indent=2)

    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate a nonlinear-chromaticity sweep map with non-zero "
            "octupoles and/or quadrupole misalignments (orbit distortion)."
        )
    )
    parser.add_argument("--qx", type=float, default=20.13)
    parser.add_argument("--qy", type=float, default=20.18)
    parser.add_argument("--xi-x", type=float, default=0.505, dest="xi_x")
    parser.add_argument("--xi-y", type=float, default=0.300, dest="xi_y")
    parser.add_argument("--octupole-setting", choices=tuple(OCTUPOLE_SETTINGS), default="default")
    parser.add_argument(
        "--seed", type=int, default=None,
        help="Orbit-distortion seed (quad shifts matched to target BPM RMS). "
             "Omit for no quad shifts.",
    )
    parser.add_argument("--target-rms-x", type=float, default=2.5e-3)
    parser.add_argument("--target-rms-y", type=float, default=1.9e-3)
    parser.add_argument("--orbit-iters", type=int, default=8)
    parser.add_argument("--line-path", default=str(DEFAULT_LINE_PATH))
    parser.add_argument("--force", action="store_true", help="Rebuild even if the map already exists.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    build_map(
        args.qx,
        args.qy,
        args.xi_x,
        args.xi_y,
        octupole_setting=args.octupole_setting,
        seed=args.seed,
        line_path=args.line_path,
        target_rms_x=args.target_rms_x,
        target_rms_y=args.target_rms_y,
        orbit_iters=args.orbit_iters,
        force=args.force,
    )
    print("\nDone.")


if __name__ == "__main__":
    main()
