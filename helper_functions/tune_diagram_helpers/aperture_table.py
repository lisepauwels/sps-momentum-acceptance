"""
aperture_table.py
==================
Build a horizontal aperture-clearance table from line geometry, replacing
`line.get_aperture_table()`.

Why: `get_aperture_table()` now measures the aperture empirically by
tracking test particles, which needs a JIT-compiled kernel
(`PrebuiltKernelNotFoundError` when no matching prebuilt kernel is cached)
and is otherwise resolution-limited (1 mm grid). `ApertureCalculator`
instead reads aperture geometry directly off each Limit* element — no
tracking, no compilation.

Known limitation: `ApertureCalculator` reads shift_x/shift_y off the
aperture element itself and does not account for any additional offset
from separate alignment elements upstream of it. Validated against real
`get_aperture_table()` output on the SPS line: agreement is within 1 mm for
~97% of elements. The remaining ~2.6% — clustered around movable-device
housings (beam stoppers, septa, scrapers: `bsmh`, `vecl`, `vvsf`, `vcaq`
near injection/extraction) — can be under-restricted by several cm, since
those devices' true jaw position isn't captured by the housing geometry
alone. Worth double-checking if a δ-limit search lands near one of those
elements.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ApertureCalculator import ApertureCalculator


@dataclass
class ApertureTable:
    name: np.ndarray
    x_aper_low: np.ndarray
    x_aper_high: np.ndarray


def build_aperture_table(line) -> ApertureTable:
    """
    Reconstruct a table of (x_aper_low, x_aper_high), one row per line
    element plus a trailing `_end_point` row, aligned with
    `line.element_names` and hence with `line.twiss4d().x` — a drop-in
    replacement for `line.get_aperture_table()` as consumed by
    `SweepTrajectory.find_delta_limit`.

    Aperture-defining elements (LimitEllipse/LimitRect/LimitRectEllipse/
    LimitRacetrack) get their extent from `ApertureCalculator`; every
    element in between inherits the extent of the nearest upstream
    aperture element, mirroring how `get_aperture_table()` carries values
    forward. Elements before the first aperture element inherit the first
    known value (the aperture wraps around from the end of the ring for a
    closed machine like the SPS).
    """
    calc = ApertureCalculator(line)
    aper_names = [ap.name for ap in calc.aperture_line]
    x_ext = calc.compute_x_extent()  # (N, 2) -> (low, high)

    name_to_idx = {name: i for i, name in enumerate(line.element_names)}
    names_all = list(line.element_names) + ["_end_point"]
    n = len(names_all)

    x_lo = np.full(n, np.nan)
    x_hi = np.full(n, np.nan)
    for nm, (lo, hi) in zip(aper_names, x_ext):
        idx = name_to_idx[nm]
        x_lo[idx] = lo
        x_hi[idx] = hi

    return ApertureTable(
        name=np.array(names_all),
        x_aper_low=_ffill(x_lo),
        x_aper_high=_ffill(x_hi),
    )


def _ffill(values: np.ndarray) -> np.ndarray:
    out = values.copy()
    last = np.nan
    for i in range(len(out)):
        if np.isnan(out[i]):
            out[i] = last
        else:
            last = out[i]
    if np.isnan(out[0]):
        first_valid = np.where(~np.isnan(out))[0]
        if len(first_valid):
            out[: first_valid[0]] = out[first_valid[0]]
    return out
