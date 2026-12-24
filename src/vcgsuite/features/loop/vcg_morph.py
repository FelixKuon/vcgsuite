# ══════════════════════════════════════════════════════════════════════════
#  VCG-MORPHOLOGIE  –  zeitaufgelöste und vektorielle Schleifenmerkmale (eingeführt 2026-10-13)
#
#  Ergänzt die schlagweisen Skalare (cycle.py) um Merkmale, die INNERHALB des Schlags auflösen:
#    - Initial-/Terminalvektoren des QRS (Auslenkung 20/30/40 ms nach Q_on bzw. vor S_off)
#    - Richtung je QRS-Drittel (Auslenkungsvektor, Winkel zwischen aufeinanderfolgenden Dritteln)
#    - vorzeichenbehaftete Schleifenfläche je Ebene (XY/XZ/YZ, Drehsinn) und normiert
#    - Geschwindigkeitsprofil über QRS-Zehntel (Anteil Bogenlänge), Lage des Geschwindigkeitsmaximums
#    - ST-Vektor-Verlauf (J, J+20 … J+80 ms gegen Grundlinie D) und ST-T-Integralvektor
#    - ventrikulärer Gradient VG = ∫(V − b_D) dt über Q_on … T_off, Betrag und Winkel zu QRS-/T-Integral
#    - konvexe Hülle (Volumen) von QRS und ST-T, Volumenverhältnis; R/T-Betragsverhältnis
#    - Dihedralwinkel zwischen QRS- und T-Schleifenebene
#    - Oktantenanteile der QRS-Bogenlänge relativ zur Grundlinie
#  Referenz für jede Auslenkung/Integration ist die Grundlinie D (`baseline.py`); ohne gültiges D-Fenster (erster Schlag,
#  kein Platz) bleiben die grundlinienabhängigen Spalten NaN, kein Rückfall auf die ungültige PQ-Basislinie.
#  Alle Spalten tragen das Präfix `VM_`.
# ══════════════════════════════════════════════════════════════════════════

from __future__ import annotations

import numpy as np
import pandas as pd

from .baseline import baseline_d_windows, previous_t_off, _column
from ._shared import beat_rows, safe, t2idx, loop_svd, median_dt

from ..._timeaxis import samples
from ..._compat import trapezoid as _TRAPZ
INIT_MS = (20, 30, 40)
TERM_MS = (20, 40)
ST_MS = (0, 20, 40, 60, 80)


def _ang(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if not (0 < na < np.inf and 0 < nb < np.inf):          # Betrag endlich heißt: alle Komponenten endlich
        return np.nan
    return float(np.degrees(np.arccos(min(max(np.dot(a, b) / (na * nb), -1.0), 1.0))))


def _signed_area(seg: np.ndarray, i: int, j: int) -> float:
    """Vorzeichenbehaftete Fläche der in der (i, j)-Ebene projizierten, durch die Sehne geschlossenen Schleife."""
    a, b = seg[:, i], seg[:, j]
    nxt = np.concatenate([seg[1:], seg[:1]])               # nächster Punkt, der letzte schließt zum ersten
    return float(0.5 * np.sum(a * nxt[:, j] - nxt[:, i] * b))


def _hull_volume(seg: np.ndarray) -> float:
    try:
        from scipy.spatial import ConvexHull
        return float(ConvexHull(seg).volume) if len(seg) >= 5 else np.nan
    except Exception:
        return np.nan


def _at(vcg, t_vcg, t):
    return vcg[t2idx(t, t_vcg)] if np.isfinite(t) else np.full(3, np.nan)


def morph_from_arrays(vcg: np.ndarray, t_vcg: np.ndarray, t_qon: float, t_soff: float,
                      t_ton: float, t_toff: float, b: np.ndarray | None, base_kind: float = np.nan) -> dict:
    """Kern: alle VM_*-Merkmale eines Schlags (oder eines Templates) aus Zeit `t_vcg`, Signal `vcg` (n×3),
    den Grenzen und der Grundlinie `b` (3-Vektor oder None -> nur grundlinienfreie Merkmale)."""
    rec: dict = {}
    if not (np.isfinite(t_qon) and np.isfinite(t_soff) and t_soff > t_qon):
        return rec
    i0, i1 = t2idx(t_qon, t_vcg), t2idx(t_soff, t_vcg)
    qrs = vcg[i0:i1 + 1]
    if len(qrs) < 8:
        return rec
    dt = median_dt(t_vcg)                                  # je Zeitachse einmal berechnet (gleicher Wert)
    k = lambda ms: samples(ms, dt)

    # ── grundlinienfreie Merkmale (Auslenkungen innerhalb des QRS, Fläche, Geschwindigkeit) ─────────────────
    for ms in INIT_MS:
        j = min(k(ms), len(qrs) - 1)
        d = qrs[j] - qrs[0]
        rec[f'VM_init{ms}_mag'] = float(np.linalg.norm(d))
        if ms == INIT_MS[-1]:
            rec.update({'VM_init40_x': d[0], 'VM_init40_y': d[1], 'VM_init40_z': d[2]})
    for ms in TERM_MS:
        j = max(len(qrs) - 1 - k(ms), 0)
        d = qrs[-1] - qrs[j]
        rec[f'VM_term{ms}_mag'] = float(np.linalg.norm(d))
        if ms == TERM_MS[-1]:
            rec.update({'VM_term40_x': d[0], 'VM_term40_y': d[1], 'VM_term40_z': d[2]})
    edges = np.linspace(0, len(qrs) - 1, 4).round().astype(int)
    thirds = [qrs[edges[m + 1]] - qrs[edges[m]] for m in range(3)]
    for m, v in enumerate(thirds, 1):
        rec.update({f'VM_third{m}_x': v[0], f'VM_third{m}_y': v[1], f'VM_third{m}_z': v[2]})
    rec['VM_third12_ang'] = _ang(thirds[0], thirds[1])
    rec['VM_third23_ang'] = _ang(thirds[1], thirds[2])
    step = np.linalg.norm(np.diff(qrs, axis=0), axis=1)
    L = float(step.sum())
    rec['VM_qrs_path'] = L
    if L > 0:
        for name, (a, b2) in (('xy', (0, 1)), ('xz', (0, 2)), ('yz', (1, 2))):
            A = _signed_area(qrs, a, b2)
            rec[f'VM_area_{name}'] = A
            rec[f'VM_area_{name}_n'] = A / (L * L)
        dec = np.array_split(step, 10)
        for m, s_ in enumerate(dec, 1):
            rec[f'VM_spd_dec{m}'] = float(s_.sum() / L)
        rec['VM_spd_peak_frac'] = float(np.argmax(step) / max(len(step) - 1, 1))
        rec['VM_spd_peak'] = float(step.max() / dt)
    rec['VM_qrs_hull_vol'] = _hull_volume(qrs)

    # ── Merkmale gegen die Grundlinie ───────────────────────────────────────────────────────────────────────
    if b is None:
        return rec
    rec['VM_base_kind'] = float(base_kind)
    q = qrs - b
    tq = t_vcg[i0:i1 + 1]
    qrs_int = np.array([_TRAPZ(q[:, c], tq) for c in range(3)]) if len(tq) > 2 else np.full(3, np.nan)
    if L > 0:
        mid = 0.5 * (q[:-1] + q[1:])
        code = (mid[:, 0] > 0).astype(int) * 4 + (mid[:, 1] > 0).astype(int) * 2 + (mid[:, 2] > 0).astype(int)
        for o in range(8):
            rec[f'VM_oct{o}'] = float(step[code == o].sum() / L)
    rmax = float(np.linalg.norm(q, axis=1).max())
    rec['VM_R_mag'] = rmax
    for ms in ST_MS:
        st = _at(vcg, t_vcg, t_soff + ms / 1000.0) - b
        rec[f'VM_st{ms}_mag'] = float(np.linalg.norm(st))
        if ms in (0, 40, 80):
            rec.update({f'VM_st{ms}_x': st[0], f'VM_st{ms}_y': st[1], f'VM_st{ms}_z': st[2]})
    rec['VM_st0_to_80_ang'] = _ang(_at(vcg, t_vcg, t_soff) - b, _at(vcg, t_vcg, t_soff + 0.08) - b)
    if np.isfinite(t_toff) and t_toff > t_soff:
        j1 = t2idx(t_toff, t_vcg)
        stt = vcg[i1:j1 + 1] - b
        ts = t_vcg[i1:j1 + 1]
        if len(ts) > 3:
            stt_int = np.array([_TRAPZ(stt[:, c], ts) for c in range(3)])
            rec.update({'VM_stt_int_x': stt_int[0], 'VM_stt_int_y': stt_int[1], 'VM_stt_int_z': stt_int[2],
                        'VM_stt_int_mag': float(np.linalg.norm(stt_int))})
            vg = qrs_int + stt_int
            rec.update({'VM_VG_x': vg[0], 'VM_VG_y': vg[1], 'VM_VG_z': vg[2], 'VM_VG_mag': float(np.linalg.norm(vg)),
                        'VM_VG_ang_qrs': _ang(vg, qrs_int), 'VM_VG_ang_stt': _ang(vg, stt_int)})
            rec['VM_qrs_stt_int_ratio'] = float(np.linalg.norm(qrs_int) / (np.linalg.norm(stt_int) + 1e-12))
            rec['VM_stt_hull_vol'] = _hull_volume(stt)
            if np.isfinite(rec.get('VM_qrs_hull_vol', np.nan)) and np.isfinite(rec['VM_stt_hull_vol']):
                rec['VM_qrs_stt_vol_ratio'] = rec['VM_qrs_hull_vol'] / (rec['VM_stt_hull_vol'] + 1e-12)
            tmax = float(np.linalg.norm(stt, axis=1).max())
            rec['VM_T_mag'] = tmax
            rec['VM_R_over_T'] = rmax / (tmax + 1e-12)
    if np.isfinite(t_ton) and np.isfinite(t_toff) and t_toff > t_ton:
        tseg = vcg[t2idx(t_ton, t_vcg):t2idx(t_toff, t_vcg) + 1]
        if len(tseg) >= 4:
            nq, nt = loop_svd(qrs)[1][2], loop_svd(tseg)[1][2]
            a_ = _ang(nq, nt)
            rec['VM_dihedral'] = a_ if not np.isfinite(a_) else min(a_, 180.0 - a_)
    return rec


def compute_vcg_morph_features(df_analysis: pd.DataFrame, df_annotations: pd.DataFrame) -> pd.DataFrame:
    """Schlagweise VCG-Morphologie (`VM_*`). `df_analysis`: Time, X, Y, Z (+ Kinematikspalten für die Grundlinie D);
    `df_annotations`: Ausgabe von `annotate_all_beats()`. Eine Zeile pro Beat (`beat_id`)."""
    vcg = df_analysis[['X', 'Y', 'Z']].to_numpy(dtype=float)
    t_vcg = df_analysis['Time'].to_numpy(dtype=float)
    ann = df_annotations.sort_values('beat_id').reset_index(drop=True)
    windows = baseline_d_windows(df_analysis, _column(ann, 't_Q_on'), previous_t_off(ann))
    records = []
    for row, w in zip(beat_rows(ann), windows):
        t_qon, t_soff = safe(row, 't_Q_on'), safe(row, 't_S_off')
        if not np.isfinite(t_soff):
            t_soff = safe(row, 't_Q_off')
        t_ton, t_toff = safe(row, 't_T_on'), safe(row, 't_T_off')
        b, kind = None, np.nan
        if np.isfinite(t_qon) and np.isfinite(t_soff) and t_soff > t_qon:
            if w is not None:
                b, kind = vcg[t2idx(w[0], t_vcg):t2idx(w[1], t_vcg)].mean(axis=0), float(w[2])
        rec = {'beat_id': int(row['beat_id'])}
        rec.update(morph_from_arrays(vcg, t_vcg, t_qon, t_soff, t_ton, t_toff, b, kind))
        records.append(rec)
    return pd.DataFrame(records)
