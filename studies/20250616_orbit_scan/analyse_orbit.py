"""
Closed orbit of the 16 June 2025 chroma scan before the RF sweep: ../reference_orbits_intensity_scans/
orbit_retrieval/analyse_orbits.py (imported, not copied) on the group 20250616_chroma_scan, outputs here.

Method as there: RF-sweep start t0 detected per cycle from the horizontal orbit, orbit window
[first sample + WINDOW_START_MS, t0 - 30 ms], mean per cycle, then mean of the cycles (NEG and POS
together). Here the radial steering starts ~500 ms after injection (1000 ms on the autumn MDs), so the
window is ~[300, 470] ms after injection: WINDOW_START_MS = 300 instead of 400 (check
output/retrieval/plots/20250616_chroma_scan/ that the orbit has settled by then).

BPMs: bad_bpms.json of 20250616 + the channels sigma-clipped in any cycle (this group only).

    python analyse_orbit.py [--no-per-cycle]       (after the SWAN fetch and import, see README)

Outputs: output/retrieval/ (rf_sweep_start.csv, mean_orbits.csv, group_mean_orbits.csv,
excluded_bpms.json, stats.csv) and output/retrieval/plots/.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "reference_orbits_intensity_scans" / "orbit_retrieval"))
import analyse_orbits as A  # noqa: E402

GROUP = "20250616_chroma_scan"
WINDOW_START_MS = 300.0


def main():
    out = HERE / "output" / "retrieval"
    out.mkdir(parents=True, exist_ok=True)
    groups = out / "groups.csv"                  # analyse_orbits reads the group names from a "group" column
    groups.write_text(f"group\n{GROUP}\n")
    A.SHOTS, A.OUT, A.PLOTS = groups, out, out / "plots"
    A.WINDOW_START_MS = WINDOW_START_MS
    A.main()


if __name__ == "__main__":
    main()
