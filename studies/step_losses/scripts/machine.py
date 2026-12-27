"""The machine of this study: 16 June 2025 orbit, quad rolls for a given |C-|, May 2026 errors, sextupole rolls.
Run from the study folder."""
import json

import numpy as np
import xtrack as xt

# Tunes and chromaticities of the MD of 16 June 2025 (xi_x knob 1.0): the model fitted to the BBQ
# (bpms figures/20250616/chroma_scan/bbq/rf_sweep/tables/model_adapted.csv)
qx, qy = 20.133, 20.204
xi_x, xi_y = 0.93, 0.23
f_rf = 200e6


def build_line(coupling, config):
    """Matched line with the quad rolls of coupling (qr1, c0.02_qr1, c0.03_qr1) and the sextupole rolls of config
    (a set of data/sext_rolls.json, or 'none'), and its skewness"""
    # 16 June 2025 orbit (LSA correctors + quad shifts) with one quad roll set of 19 Aug 2026, scaled to |C-| 0.008, 0.02
    # or 0.03 on 19 Aug (same pattern, roll seed 18): sps-xsuite-model/orbit-model2/lines/20250616_chroma_scan/step3a_q1_<coupling>.json
    line = xt.load(f'data/lines/20250616_{coupling}.json')
    env = line.env

    # RF: only actcse.31632, 3 MV, 200 MHz
    _, cavity_names = line.get_elements_of_type(xt.Cavity)
    for cav in cavity_names:
        line[cav].frequency = f_rf
        line[cav].lag = 180
        line[cav].voltage = 0
    line['actcse.31632'].voltage = 3.0e6

    # Errors: May 2026 fitted multipoles
    errors = json.load(open('data/errors_20260526.json'))
    tte = env.elements.get_table()
    for family, element_type in [('mba', 'RBend'), ('mbb', 'RBend'), ('qf', 'Quadrupole'), ('qd', 'Quadrupole')]:
        knl = np.zeros(6)
        for b, value in errors[family].items():
            knl[int(b[1:]) - 1] = value            # b3 -> knl[2]
        for nn in tte.rows[tte.element_type == element_type].rows[f'{family}.*'].name:
            env[nn].knl = knl

    # Sextupole rolls (lsf, lsd; 100 urad rms)
    # skewness: |h2001| (drives 2Qx - Qy) of the set, divided by the median of the 50 sets
    skewness = 0.
    if config != 'none':
        roll_set = json.load(open('data/sext_rolls.json'))[config]
        skewness = roll_set['h2001_over_median']
        for name, roll in roll_set['rolls'].items():
            line.element_dict[name].rot_s_rad = roll

    # Match tune and chroma
    env['qph_setvalue'] = xi_x
    env['qpv_setvalue'] = xi_y
    line.match(
        method='6d',
        vary=[
            xt.VaryList(['kqf0', 'kqd0'], step=1e-8),
            xt.VaryList(['qph_setvalue', 'qpv_setvalue'], step=1e-4),
        ],
        targets=[
            xt.TargetSet(qx=qx, qy=qy, tol=1e-6),
            xt.TargetSet(dqx=xi_x*qx, dqy=xi_y*qy, tol=1e-2),
        ])
    return line, skewness


def set_qx_offset(line, qx_offset):
    """Shift Qx of the matched line by qx_offset with the tune knob qh_setvalue (kqf, kqd = kqf0, kqd0 + its
    calibrated response; qv_setvalue untouched), without rematching: one central optics for the whole study, every job
    the same machine but its Qx. Not called dqx: that is the chromaticity in Xsuite."""
    line.env['qh_setvalue'] = line.env['qh_setvalue'] + qx_offset
