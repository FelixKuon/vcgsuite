# ══════════════════════════════════════════════════════════════════════════
#  HIERARCHISCHE BEAT-ANNOTATION
# ══════════════════════════════════════════════════════════════════════════

from __future__ import annotations

import numpy as np
import pandas as pd

from .features import detect_consensus
from ..kinematics.constants import HIERARCHICAL_STRATEGIES, HIERARCHICAL_WINDOWS, Q_OFF_OFFSET_S


def annotate_beat_hierarchical(df: pd.DataFrame, r_peak_t: float,
                               r_turn_t: float | None = None) -> dict:
    """
    Annotiert einen einzelnen Beat hierarchisch: ausgehend von R_peak+ (und
    optional R_turn) werden nacheinander S/Q-Grenzen, P-Komplex und T-Welle
    per Konsens-Voting (siehe `detect_consensus`) lokalisiert. Spätere
    Marker referenzieren dabei frühere Marker als Anker (z. B. sucht T_on
    relativ zu S_off, nicht relativ zu R_peak).

    Die Suchfenstergrenzen (lo_ms/hi_ms je Marker) stammen aus
    `vcgsuite.kinematics.constants.HIERARCHICAL_WINDOWS` statt hartcodierter
    Zahlen im Funktionskörper (siehe dortiger Kommentar zur Konsolidierung
    der alten WINDOWS_LOCAL-Konstante).

    Parameters
    ----------
    r_turn_t : float oder None
        Wenn übergeben, wird R_turn direkt gesetzt (deterministisch).
        Sonst Fallback auf detect_consensus.

    Returns
    -------
    res : dict  –  Marker-Name → Zeitpunkt [s] (oder NaN).
    """
    res = {'R_peak+': r_peak_t}

    def find(marker, anchor_t):
        if np.isnan(anchor_t):
            return np.nan
        w = HIERARCHICAL_WINDOWS[marker]
        return detect_consensus(df, anchor_t, w['lo_ms'], w['hi_ms'], HIERARCHICAL_STRATEGIES[marker])[0]

    # ── Stufe 2: relativ zu R_peak ────────────────────────────────────────
    if r_turn_t is not None and not np.isnan(r_turn_t):
        res['R_turn'] = r_turn_t                        # ← deterministisch
    else:
        res['R_turn'] = find('R_turn', r_peak_t)
    for marker in ('S_on', 'S_off', 'Q_on'):
        res[marker] = find(marker, r_peak_t)
    res['Q_off'] = r_peak_t + Q_OFF_OFFSET_S

    # ── Stufe 3a: P-Komplex ───────────────────────────────────────────────
    res['P_peak'] = find('P_peak', r_peak_t)
    res['P_on'] = find('P_on', res['P_peak'])
    res['P_off'] = find('P_off', res['P_peak'])

    # ── Stufe 3b: T-Welle, jeder Marker relativ zum vorigen ───────────────
    res['T_on'] = find('T_on', res['S_off'])
    res['T_turn1'] = find('T_turn1', res['T_on'])
    res['T_turn2'] = find('T_turn2', res['T_turn1'])
    res['T_off'] = find('T_off', res['T_turn2'])

    return res
