# ══════════════════════════════════════════════════════════════════════════
#  GRUNDLINIE D  –  isoelektrische Referenz zwischen T-Ende und nächster P-Welle
#
#  Validiert an LUDB (92 % der Fenster
#  frei von P-Welle; die alte TP-Grundlinie [P_on-40, P_on-5] ms lag zu 79 % in der P-Welle,
#  weil `P_on` der Bibliothek im Median 53 ms zu spät liegt).
#
#  Vorab festgelegt (nicht getunt):
#    D2  flachstes 35-ms-Fenster (kleinste 3D-Weglänge) in [T_off_prev + 30, P_peak_C - 60] ms,
#        Schritt 5 ms
#    D1  Rückfall: [T_off_prev + 40, T_off_prev + 75] ms
#  Das Fenster muss vor `Q_on` enden.
#
#  `P_peak_C` ist die P-Spitze, gesucht RELATIV ZU Q_ON in [Q_on-230, Q_on-40] ms (frühester Rand
#  nicht vor T_off_prev + 20 ms) mit denselben Konsensmerkmalen wie die Bibliothek. Sie dient hier
#  NUR als Orientierungspunkt für die Fenstersuche und wird nicht als P-Marker ausgegeben; die
#  P-Marker der Bibliothek (`HIERARCHICAL_WINDOWS["P_*"]`) bleiben unverändert.
# ══════════════════════════════════════════════════════════════════════════

from __future__ import annotations

import numpy as np
import pandas as pd

from ._shared import time_rows
from ..._flattest import flattest_starts
from ..._timeaxis import ascending

D_WIN_S = 0.035        # Fensterlänge
D_STEP_S = 0.005       # Schrittweite der Suche
D2_AFTER_TOFF_S = 0.030
D2_BEFORE_PPEAK_S = 0.060
D1_AFTER_TOFF_S = (0.040, 0.075)
PPEAK_C_RANGE_MS = (-230.0, -40.0)
PPEAK_C_AFTER_TOFF_S = 0.020
D_MIN_SAMPLES = 3
LOCAL_PAD_S = 0.050    # Rand des Signalausschnitts je Schlag (nur Laufzeit; alle Fenster liegen darin)


def _local(df: pd.DataFrame | None, t_qon: float, prev_t_off: float) -> pd.DataFrame | None:
    """Ausschnitt um [vorheriges T-Ende, Q_on], der alle Suchfenster von D und `p_peak_c` enthält (ab
    `Q_on - 230 ms` bzw. `T_off_prev`, bis vor `Q_on`). Gleiche Ergebnisse wie auf dem ganzen Signal, aber linear statt
    quadratisch in der Aufnahmedauer.

    Achtung: `p_peak_c` sieht so den Median der Zeitschritte nur dieses Ausschnitts (in `extract_features`). Das ist
    gleichgültig, solange es nur über `r_raw`/`r_normalized` abstimmt (beide ohne dt); wer dort Merkmale mit dt
    (Ableitungen, lokale Fenster) aufnimmt, muss die Gleichheit neu prüfen."""
    if df is None:
        return None
    lo = min(prev_t_off, t_qon + PPEAK_C_RANGE_MS[0] / 1000.0) - LOCAL_PAD_S
    return time_rows(df, lo, t_qon + LOCAL_PAD_S)


def p_peak_c(df_a: pd.DataFrame, t_qon: float, prev_t_off: float) -> float:
    """P-Spitze relativ zu `Q_on` (nur Orientierungspunkt für die Grundlinie D), sonst NaN."""
    from ...annotation.features import detect_consensus
    if not np.isfinite(t_qon):
        return np.nan
    lo, hi = PPEAK_C_RANGE_MS
    if np.isfinite(prev_t_off):
        lo = max(lo, (prev_t_off + PPEAK_C_AFTER_TOFF_S - t_qon) * 1000.0)
    if hi - lo < 20:
        return np.nan
    pk, _ = detect_consensus(df_a, t_qon, lo, hi, [("r_raw", "MAX"), ("r_normalized", "MAX")])
    return float(pk) if np.isfinite(pk) else np.nan


def baseline_d_window(df_sig: pd.DataFrame, t_qon: float, prev_t_off: float,
                      df_kin: pd.DataFrame | None = None) -> tuple[float, float, int] | None:
    """Fenster (Start s, Ende s, Art) der Grundlinie D; Art 2 = flachstes Fenster, 1 = Rückfall; sonst None.

    `df_sig`: Spalten Time, X, Y, Z. `df_kin`: DataFrame mit den Kinematikspalten für `p_peak_c`
    (Default: `df_sig`). Ohne `prev_t_off` oder ohne gültiges Fenster: None.
    """
    if not (np.isfinite(t_qon) and np.isfinite(prev_t_off)):
        return None
    df_sig, df_kin = _local(df_sig, t_qon, prev_t_off), _local(df_kin, t_qon, prev_t_off)
    t = df_sig['Time'].to_numpy()
    V = df_sig[['X', 'Y', 'Z']].to_numpy()
    try:
        pk = p_peak_c(df_sig if df_kin is None else df_kin, t_qon, prev_t_off)
    except Exception:
        pk = np.nan
    cands = []
    if np.isfinite(pk) and pk - D2_BEFORE_PPEAK_S - (prev_t_off + D2_AFTER_TOFF_S) >= D_WIN_S:
        best, bs = np.inf, np.nan
        for s0 in np.arange(prev_t_off + D2_AFTER_TOFF_S, pk - D2_BEFORE_PPEAK_S - D_WIN_S + 1e-9, D_STEP_S):
            i0, i1 = np.searchsorted(t, s0), np.searchsorted(t, s0 + D_WIN_S)
            if i1 - i0 < D_MIN_SAMPLES:
                continue
            length = np.linalg.norm(np.diff(V[i0:i1], axis=0), axis=1).sum()
            if length < best:
                best, bs = length, s0
        if np.isfinite(bs):
            cands.append((2, bs, bs + D_WIN_S))
    cands.append((1, prev_t_off + D1_AFTER_TOFF_S[0], prev_t_off + D1_AFTER_TOFF_S[1]))
    for kind, s0, s1 in cands:
        if s1 < t_qon:
            i0, i1 = np.searchsorted(t, s0), np.searchsorted(t, s1)
            if i1 - i0 >= D_MIN_SAMPLES:
                return float(s0), float(s1), kind
    return None


def baseline_d(df_sig: pd.DataFrame, t_qon: float, prev_t_off: float,
               df_kin: pd.DataFrame | None = None) -> tuple[np.ndarray | None, int | None]:
    """Grundlinie D als 3-Vektor (Mittel über das Fenster von `baseline_d_window`) und Art; sonst (None, None)."""
    w = baseline_d_window(df_sig, t_qon, prev_t_off, df_kin)
    if w is None:
        return None, None
    df_sig = _local(df_sig, t_qon, prev_t_off)
    t = df_sig['Time'].to_numpy()
    i0, i1 = np.searchsorted(t, w[0]), np.searchsorted(t, w[1])
    return df_sig[['X', 'Y', 'Z']].to_numpy()[i0:i1].mean(axis=0), w[2]


_KIN_COLS = ('Curvature', 'A_abs', 'V_abs', 'Torsion')      # ohne diese Spalten findet `p_peak_c` nichts (Rückfall D1)


def baseline_d_windows(df_sig: pd.DataFrame, t_qon, prev_t_off) -> list:
    """`baseline_d_window` für alle Schläge auf einmal (dieselben Fenster bis aufs Bit): je Schlag (Start, Ende, Art) oder None."""
    from ...annotation.batch import Signals, consensus_batch
    q, p = np.asarray(t_qon, float), np.asarray(prev_t_off, float)
    t = df_sig['Time'].to_numpy()
    if not ascending(t):
        return [baseline_d_window(df_sig, a, b) for a, b in zip(q, p)]
    ok = np.isfinite(q) & np.isfinite(p)
    pk = np.full(len(q), np.nan)
    if ok.any() and all(c in df_sig for c in _KIN_COLS):
        lo = np.maximum(PPEAK_C_RANGE_MS[0], (p + PPEAK_C_AFTER_TOFF_S - q) * 1000.0)
        use = ok & (PPEAK_C_RANGE_MS[1] - np.where(ok, lo, 0.0) >= 20)
        pk[use] = consensus_batch(Signals(df_sig), q[use], lo[use], PPEAK_C_RANGE_MS[1], [("r_raw", "MAX"), ("r_normalized", "MAX")])
    none = np.empty(0)
    starts = [np.arange(b + D2_AFTER_TOFF_S, k - D2_BEFORE_PPEAK_S - D_WIN_S + 1e-9, D_STEP_S)
              if k - D2_BEFORE_PPEAK_S - (b + D2_AFTER_TOFF_S) >= D_WIN_S else none for k, b in zip(pk.tolist(), p.tolist())]
    best = flattest_starts(t, df_sig[['X', 'Y', 'Z']].to_numpy(), starts, D_WIN_S, D_MIN_SAMPLES)
    out: list = [None] * len(q)
    for i in np.flatnonzero(ok):
        cands = [(2, best[i], best[i] + D_WIN_S)] if np.isfinite(best[i]) else []
        cands.append((1, p[i] + D1_AFTER_TOFF_S[0], p[i] + D1_AFTER_TOFF_S[1]))
        for kind, s0, s1 in cands:
            if s1 < q[i] and t.searchsorted(s1) - t.searchsorted(s0) >= D_MIN_SAMPLES:
                out[i] = (float(s0), float(s1), kind)
                break
    return out


def previous_t_off(df_beats: pd.DataFrame) -> np.ndarray:
    """`t_T_off` des jeweils vorigen Schlags (Zeilenreihenfolge), beim ersten NaN."""
    v = df_beats['t_T_off'].to_numpy(float) if 't_T_off' in df_beats else np.full(len(df_beats), np.nan)
    return np.concatenate([[np.nan], v[:-1]])[:len(df_beats)]


def _column(df: pd.DataFrame, name: str) -> np.ndarray:
    return df[name].to_numpy(float) if name in df else np.full(len(df), np.nan)


def geometry_frame(df_a: pd.DataFrame) -> pd.DataFrame:
    """Kopie von `df_a`, deren Signalspalten das 0.5-Hz-Signal der Geometrie sind: X/Y/Z aus Xg/Yg/Zg und jede
    Kanalspalte `c` aus `c_g` (so legt `pipeline` sie ab). Zeit und Kinematikspalten (Annotationsgrundlage) bleiben
    unverändert. Ohne diese Spalten: unveränderte Kopie. Für `compute_*_features(df_geo, df_b, ...)` verwenden; die
    Annotation `df_b` kommt weiter aus `df_a`."""
    out = df_a.copy()
    for c in df_a.columns:
        src = f"{c}_g" if f"{c}_g" in df_a.columns else (f"{c}g" if c in ("X", "Y", "Z") and f"{c}g" in df_a.columns else None)
        if src is not None:
            out[c] = df_a[src].to_numpy()
    out.attrs = dict(df_a.attrs)
    return out
