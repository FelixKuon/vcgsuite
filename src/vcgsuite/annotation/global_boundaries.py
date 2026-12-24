"""Optionale globale Wellengrenzen auf dem 3D-VCG: QRS-Beginn/-Ende (Q3) und T-Ende (T3).

Q3, T3 und M3 nutzen nur Vektorbeträge und 3D-Weglängen und sind damit rotationsinvariant: eine Drehung der Herzachse
(Atmung, Elektrodenlage) ändert keinen Zeitpunkt. Sie ergänzen die hierarchische Annotation um neue Spalten und verändern
keine bestehende; der Standard der Bibliothek bleibt unverändert.

Validierung auf LUDB (500 Hz, 0.5-Hz-Geometriesignal, Entwicklung gerade / Test ungerade Record-IDs; Prinzip und Zahlen in
`docs/global_delineation.md`):

- **T3**: Tangente am absteigenden Schenkel von ‖V − b‖. Test: Fehler gegen das globale T-Ende
  −11.9 ± 42.1 ms (Bibliothek +96.6 ± 66.2), F1 T_off 92.1 % (30.2 %), QT-Streuung von Schlag zu Schlag 8.5 ms (27.4).
  Vorab-Regel erfüllt.
- **Q3**: Schwellenkreuzung der Raumgeschwindigkeit. Test: Schlag-zu-Schlag-SD der QRS-Dauer 2.05 ms
  (Bibliothek 10.07), Fehler gegen die globale QRS-Dauer −8.8 ± 15.8 ms, rauschrobust. Vorab-Regel **nicht**
  erfüllt: in 2.5 % der Schläge kein QRS-Beginn (F1 QRS_on −1.3 pp). Deshalb nur als Option
  aufgenommen; fehlende Werte sind NaN, es gibt keinen Rückfall auf die Bibliotheksgrenze.

- **M3**: P-Welle über den Abstand des Vektors von der lokalen Grundlinie (flachstes 35-ms-Fenster zwischen
  vorigem T-Ende und QRS-Beginn); P-Spitze = höchstes inneres Maximum, Beginn/Ende = Schwelle 0.10 · Spitze oder erstes inneres Minimum.
  Test: P-Beginn-Fehler 47 → 8 ms gegen Ableitung II; Vorab-Regel nur zu 2 von 4 Bedingungen erfüllt (PR-Strecke, F1 P_off). Mit dem T3-Ende des
  Vorschlags als Anker wird die P-Welle in 98.3 % der Schläge gefunden (93.9 % mit Bibliotheks-T_off); auf PTB-XL PR-AUC für AV-Block 1. Grades
  0.75 → 0.85. Deshalb nur als Option aufgenommen; `use_m3_p_wave` setzt sie für alle folgenden Merkmale ein.
- Der **T-Beginn** bleibt bei der Bibliothek: eine Fassung nach demselben Prinzip hat ihre Vorab-Regel verfehlt.

Gemeinsames Prinzip: eine Grenze ist der Zeitpunkt, an dem eine blickwinkelunabhängige Größe — Abstand des Vektors von seiner lokalen
Grundlinie oder seine Raumgeschwindigkeit — eine Schwelle kreuzt oder per Tangente auf null zuläuft (`docs/global_delineation.md`).

Die Parameter sind an LUDB (500 Hz, 10-s-Aufnahmen, überwiegend Sinusrhythmus) gewählt; Übertrag auf andere Abtastraten,
Rhythmen und Elektrodensysteme (EASI) ist nicht geprüft.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d

from .._core import core
from .._flattest import flattest_starts
from .._timeaxis import ascending, first_index

Q3_ON_G = 0.03      # QRS-Beginn: Raumgeschwindigkeit < g · Maximum über >= 6 ms (rückwärts ab R)
Q3_OFF_G = 0.05     # QRS-Ende:   Raumgeschwindigkeit < g · Maximum über >= 8 ms (vorwärts ab R)
M3_F = 0.10         # P-Beginn/-Ende: Abstand zur lokalen Grundlinie <= f · Wert an der P-Spitze
P_SEARCH_S = (0.250, 0.035)   # Suchintervall von M3 vor dem QRS-Beginn, auch für `p_similarity`
P_SIM_MIN = 0.5     # P gilt als bestätigt, wenn der Abschnitt vor dem QRS dem der übrigen Schläge so ähnlich ist


def _ix(t: np.ndarray, x: float) -> int:
    return int(np.clip(first_index(t, x), 0, len(t) - 1))


def _baseline(t: np.ndarray, Vs: np.ndarray, cs: np.ndarray, R: float, fs: float) -> np.ndarray:
    """Mittelvektor des flachsten 20-ms-Fensters (kleinste 3D-Weglänge, Schritt 2 ms) in [R − 150, R − 30] ms."""
    w, step = int(0.020 * fs), int(0.002 * fs)
    lo, hi = _ix(t, R - 0.150), _ix(t, R - 0.030)
    starts = np.arange(lo, max(hi - w, lo + 1), max(step, 1))
    i0 = starts[np.argmin(cs[starts + w - 1] - cs[starts])]
    return Vs[i0:i0 + w].mean(axis=0)


def _cumpath(Vs: np.ndarray) -> np.ndarray:
    return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(Vs, axis=0), axis=1))])


def _smooth_q3(V, fs: float) -> np.ndarray:
    return uniform_filter1d(np.asarray(V, float), size=max(int(round(0.010 * fs)), 1), axis=0, mode="nearest")


def _smooth_t3(V, fs: float) -> np.ndarray:
    return uniform_filter1d(np.asarray(V, float), size=int(0.020 * fs), axis=0, mode="nearest")


def qrs_bounds_q3(t, V, r_peaks, fs: float, on_g: float = Q3_ON_G, off_g: float = Q3_OFF_G):
    """QRS-Beginn und -Ende je R-Zacke per Schwellenkreuzung der Raumgeschwindigkeit.

    Args:
        t: Zeitachse in s, Länge N.
        V: VCG, Form (N, 3) — empfohlen das 0.5-Hz-Geometriesignal (`Xg/Yg/Zg`).
        r_peaks: R-Zacken-Zeitpunkte in s (aufsteigend).
        fs: Abtastrate in Hz.
    Returns:
        Array (n, 2) mit (QRS_on, QRS_off) in s; NaN, wenn innerhalb R − 150 ms bzw. R + 200 ms nichts gefunden wird.
    """
    t = np.asarray(t, float)
    Vs = _smooth_q3(V, fs)
    s = np.linalg.norm(np.gradient(Vs, axis=0) * fs, axis=1)
    n6, n8 = int(0.006 * fs), int(0.008 * fs)
    out = []
    for R in np.asarray(r_peaks, float):
        iR, a, z = _ix(t, R), _ix(t, R - 0.060), _ix(t, R + 0.060)
        smax = s[a:z + 1].max()
        on = off = np.nan
        run, j0 = 0, None
        for j in range(iR, _ix(t, R - 0.150) - 1, -1):
            if s[j] < on_g * smax:
                j0 = j if run == 0 else j0
                run += 1
                if run >= n6:
                    on = t[j0]
                    break
            else:
                run = 0
        run, j0 = 0, None
        for j in range(iR, _ix(t, R + 0.200) + 1):
            if s[j] < off_g * smax:
                j0 = j if run == 0 else j0
                run += 1
                if run >= n8:
                    off = t[j0]
                    break
            else:
                run = 0
        out.append((on, off))
    return np.array(out, float).reshape(-1, 2)


def t_off_t3(t, V, r_peaks, fs: float):
    """T-Ende je R-Zacke: Tangente am steilsten Punkt des absteigenden Schenkels von ‖V − b(t)‖.

    b(t) ist die Grundlinie (flachstes 20-ms-Fenster vor dem QRS) dieses und des folgenden Schlags, linear dazwischen
    interpoliert. T-Scheitel = Maximum in [R + 150 ms, R + min(600 ms, 0.7 · RR)]; Suche bis min(Scheitel + 300 ms,
    nächste R − 100 ms), steilster Abfall nur bis zum ersten inneren lokalen Minimum. Ergebnis: Schnitt der Tangente mit
    null, begrenzt auf das Suchintervall; NaN, wenn kein Abfall gefunden wird.
    """
    t = np.asarray(t, float)
    R_list = np.asarray(r_peaks, float)
    Vs = _smooth_t3(V, fs)
    cs = _cumpath(Vs)
    base = [_baseline(t, Vs, cs, R, fs) for R in R_list]
    out = []
    for k, R in enumerate(R_list):
        Rn = R_list[k + 1] if k + 1 < len(R_list) else None
        a = _ix(t, R + 0.150)
        z = _ix(t, R + (min(0.600, 0.7 * (Rn - R)) if Rn is not None else 0.600))
        e = _ix(t, R + 0.900) if Rn is None else _ix(t, Rn - 0.030)
        tt = t[a:e + 1]
        b = (base[k][None] + np.outer((tt - R) / (Rn - R), base[k + 1] - base[k])) if Rn is not None else base[k][None]
        r = np.linalg.norm(Vs[a:e + 1] - b, axis=1)
        if z <= a:
            out.append(np.nan)
            continue
        ja = int(np.argmax(r[:z - a + 1]))
        ta = tt[ja]
        lim = min(ta + 0.300, (Rn - 0.100) if Rn is not None else ta + 0.300)
        seg = r[ja:int(first_index(tt, lim)) + 1]
        if len(seg) < 3:
            out.append(np.nan)
            continue
        jm = next((j for j in range(1, len(seg) - 1) if seg[j] <= seg[j - 1] and seg[j] < seg[j + 1]), len(seg) - 1)
        seg = seg[:jm + 1]
        if len(seg) < 3:
            out.append(np.nan)
            continue
        sl = np.gradient(seg) * fs
        j = int(np.argmin(sl))
        out.append(min(tt[ja + j] + seg[j] / -sl[j], lim) if sl[j] < 0 else np.nan)
    return np.asarray(out, float)


def _flattest_window(t, V, lo, hi, w=0.035, step=0.005):
    """Beginn des 35-ms-Fensters mit kleinster 3D-Weglänge in [lo, hi] (Schritt 5 ms); NaN, wenn keines passt."""
    a, z = first_index(t, lo), first_index(t, hi + w)          # nur der Ausschnitt um den Suchbereich
    return flattest_starts(t[a:z], V[a:z], [np.arange(lo, hi - w + 1e-9, step)], w)[0]


def p_wave_m3(t, V, q_on, t_off_prev, fs: float, f: float = M3_F):
    """P-Beginn, -Spitze, -Ende für einen Schlag (M3). Gibt (P_on, P_peak, P_off) in s zurück, NaN wenn kein P gefunden.

    Args:
        q_on: QRS-Beginn dieses Schlags (validiert mit dem Bibliotheks-`t_Q_on`).
        t_off_prev: T-Ende des vorigen Schlags (validiert mit T3); NaN erlaubt.
    Suchintervall [max(t_off_prev + 20 ms, q_on − 250 ms), q_on − 35 ms]; Grundlinie = Mittelvektor des flachsten 35-ms-Fensters in
    [t_off_prev + 30 ms, q_on − 60 ms]; r_rel = ‖V − b‖ (gleitendes Mittel 15 ms); Spitze = höchstes inneres Maximum; Beginn/Ende = frühester
    Zeitpunkt (von der Spitze aus gesehen) mit r_rel ≤ f · Spitze oder erstes inneres Minimum, sonst Intervallrand.
    """
    nan3 = (np.nan, np.nan, np.nan)
    if not np.isfinite(q_on):
        return nan3
    lo = q_on - 0.250
    if np.isfinite(t_off_prev):
        lo = max(lo, t_off_prev + 0.020)
    hi = q_on - 0.035
    if hi - lo < 0.050:
        return nan3
    b_lo = (t_off_prev + 0.030) if np.isfinite(t_off_prev) else q_on - 0.250
    b_hi = q_on - 0.060
    if b_hi - b_lo < 0.035:
        return nan3
    bs = _flattest_window(t, V, b_lo, b_hi)
    if not np.isfinite(bs):
        return nan3
    i0, i1 = first_index(t, bs), first_index(t, bs + 0.035)
    b = V[i0:i1].mean(axis=0)
    a, z = first_index(t, lo), first_index(t, q_on)
    n = max(int(round(0.015 * fs)), 1)
    r = np.convolve(np.linalg.norm(V[a:z] - b, axis=1), np.ones(n) / n, mode="same")
    tt = t[a:z]
    j_hi = first_index(tt, hi)
    cand = [j for j in range(1, min(j_hi, len(r) - 1)) if r[j] > r[j - 1] and r[j] >= r[j + 1]]
    if not cand:
        return nan3
    jp = max(cand, key=lambda j: r[j])
    thr = f * r[jp]
    j_off_max = min(first_index(tt, q_on - 0.010), len(r) - 1)
    jon = next((j for j in range(jp - 1, 0, -1) if r[j] <= thr or (r[j] < r[j - 1] and r[j] <= r[j + 1])), 0)
    joff = next((j for j in range(jp + 1, j_off_max) if r[j] <= thr or (r[j] < r[j - 1] and r[j] <= r[j + 1])), j_off_max)
    return tt[jon], tt[jp], tt[joff]


def p_similarity(t, V, q_on, fs: float) -> np.ndarray:
    """Ähnlichkeit des Abschnitts vor dem QRS zwischen den Schlägen, je Schlag ein Wert in [−1, 1].

    Abschnitt [Q_on − 250, Q_on − 35] ms (Suchintervall von M3), Mittelwert abgezogen; Kosinus-Ähnlichkeit (Summe der 3D-Skalarprodukte) mit
    dem punktweisen Median der übrigen Schläge. Eine P-Welle wiederholt sich von Schlag zu Schlag, Flimmerwellen nicht. Der Median wird je Achse
    gebildet, der Wert ist deshalb nur annähernd drehinvariant (PTB-XL, zufällige Drehung: Änderung im Median 0.003 bei Sinusrhythmus, 0.03 bei
    Vorhofflimmern).
    NaN, wenn der Abschnitt nicht in der Aufnahme liegt oder weniger als vier Schläge auswertbar sind.
    """
    t, V, q_on = np.asarray(t, float), np.asarray(V, float), np.asarray(q_on, float)
    a, b = P_SEARCH_S
    n = int(round((a - b) * fs))
    out = np.full(len(q_on), np.nan)
    keep, segs = [], []
    for k, q in enumerate(q_on):
        if not np.isfinite(q) or q - a < t[0]:
            continue
        i = int(first_index(t, q - a))
        if i + n <= len(t):
            keep.append(k)
            segs.append(V[i:i + n] - V[i:i + n].mean(axis=0))
    if len(keep) < 4:
        return out
    S = np.array(segs)
    M = _median_of_others(S)
    dot = (S * M).reshape(len(S), -1).sum(axis=1)
    for j, k in enumerate(keep):
        out[k] = dot[j] / (np.linalg.norm(S[j]) * np.linalg.norm(M[j]) + 1e-15)
    return out


def _median_of_others(S: np.ndarray) -> np.ndarray:
    """`np.median(np.delete(S, j, axis=0), axis=0)` für jedes j, mit einmaligem Sortieren (Aufwand wächst nicht quadratisch mit den Schlägen).

    Fehlt ein Wert <= s[k], rückt der nächste nach: der k-te der übrigen ist s[k + 1], sonst s[k]."""
    m = len(S) - 1
    lo, hi = (m - 1) // 2, m // 2
    s = np.partition(S, (lo, lo + 1, hi, hi + 1), axis=0)
    a = np.where(S > s[lo], s[lo], s[lo + 1])
    out = a if lo == hi else (a + np.where(S > s[hi], s[hi], s[hi + 1])) / 2
    return np.where(np.isnan(S).any(axis=0), np.nan, out)


def use_m3_p_wave(df_beats: pd.DataFrame, require_confirmed: bool = False) -> pd.DataFrame:
    """Setzt M3 als P-Grenzen ein: `t_P_on`, `t_P_peak`, `t_P_off` kommen aus den `_m3`-Spalten, alle folgenden Merkmale rechnen damit.

        df_beats = add_global_boundaries(df_beats, df_analysis)
        df_beats = use_m3_p_wave(df_beats)              # danach compute_p_wave_features usw. wie gewohnt

    Ohne gefundenes P sind die Grenzen NaN, es gibt keinen Rückfall. Die bisherigen Werte bleiben als `t_P_*_lib` erhalten. Nicht der Standard:
    M3 ist deutlich genauer (LUDB-Testsatz, P-Beginn im Median 8 statt 47 ms zu spät), hat seine Vorab-Regel aber nur zu 2 von 4 Bedingungen erfüllt.

    Args:
        require_confirmed: P nur bei `P_confirmed_m3` übernehmen. Unterdrückt die meisten falschen P bei Vorhofflimmern, kostet aber echte
            P-Wellen (Sinusrhythmus rund 4 %, AV-Block 1. Grades rund 6 % der Schläge) und braucht mindestens vier Schläge.
    """
    names = ("t_P_on", "t_P_peak", "t_P_off")
    need = [f"{c}_m3" for c in names] + (["P_confirmed_m3"] if require_confirmed else [])
    missing = [c for c in need if c not in df_beats]
    if missing:
        raise ValueError(f"Spalten fehlen: {missing}. Zuerst add_global_boundaries(df_beats, df_analysis) aufrufen.")
    out = df_beats.copy()
    ok = out["P_confirmed_m3"].astype(bool) if require_confirmed else pd.Series(True, index=out.index)
    for c in names:
        if f"{c}_lib" not in out and c in out:
            out[f"{c}_lib"] = out[c]
        out[c] = out[f"{c}_m3"].where(ok)
    out.attrs["p_wave"] = "m3_confirmed" if require_confirmed else "m3"
    return out


def add_global_boundaries(df_beats: pd.DataFrame, df_analysis: pd.DataFrame, vcg_cols=None,
                          qrs: bool = True, t_off: bool = True, p: bool = True) -> pd.DataFrame:
    """Ergänzt `df_beats` um `t_Q_on_q3`, `t_S_off_q3` (Q3), `t_T_off_t3` (T3) und `t_P_on_m3`, `t_P_peak_m3`, `t_P_off_m3` (M3, Anker:
    Bibliotheks-`t_Q_on` und T3-Ende des vorigen Schlags). Bestehende Spalten bleiben unverändert.

    Mit `p=True` kommen zwei gekennzeichnete Zusatzspalten dazu: `P_sim_m3` (`p_similarity`) und `P_confirmed_m3` (M3 findet P und `P_sim_m3` ≥ 0.5).
    PTB-XL-Test: bestätigt bei Sinusrhythmus 92 %, AV-Block 1. Grades 85 %, Vorhofflimmern 29 % der Schläge (M3 allein 97 / 91 / 86 %). Vorab-Regel
    **nicht** erfüllt (AV-Block knapp verfehlt); Vorhofflattern wird oft bestätigt. Kein Rhythmusdetektor.

    Args:
        df_beats: Ausgabe von `annotate_all_beats` (eine Zeile je Schlag, Spalte `t_R_peak+`).
        df_analysis: Signal-DataFrame mit `Time` und VCG-Spalten; `attrs["fs"]` oder gleichmäßige Zeitachse.
        vcg_cols: VCG-Spalten; Standard `("Xg", "Yg", "Zg")` (0.5-Hz-Geometriesignal, so validiert), sonst `("X", "Y", "Z")`.
    Returns:
        Kopie von `df_beats` mit den neuen Spalten; `attrs["global_boundaries_vcg"]` nennt die verwendeten Spalten.
    """
    if vcg_cols is None:
        vcg_cols = ("Xg", "Yg", "Zg") if all(c in df_analysis for c in ("Xg", "Yg", "Zg")) else ("X", "Y", "Z")
    t = df_analysis["Time"].to_numpy(float)
    fs = float(df_analysis.attrs.get("fs") or round(1.0 / np.median(np.diff(t)), 4))    # 250,0000 statt 249,99999: int(0.02 * fs)
    V = df_analysis[list(vcg_cols)].to_numpy(float)
    out = df_beats.copy()
    R = out["t_R_peak+"].to_numpy(float)
    ok = np.isfinite(R)
    order = np.argsort(R[ok])
    idx = np.flatnonzero(ok)[order]
    kernel = core() if len(t) > 2 and ascending(t) and np.isfinite(V).all() else None   # Rust-Kern: dieselbe Rechnung, sonst Python
    if kernel is not None and (qrs or t_off or p):
        qt = kernel.qrs_t_bounds(t, _smooth_q3(V, fs), _smooth_t3(V, fs), R[idx], fs, Q3_ON_G, Q3_OFF_G)
    if qrs:
        qq = qrs_bounds_q3(t, V, R[idx], fs) if kernel is None else qt[:, :2]
        for col, j in (("t_Q_on_q3", 0), ("t_S_off_q3", 1)):
            v = np.full(len(out), np.nan)
            v[idx] = qq[:, j]
            out[col] = v
    to = None if not (t_off or p) else t_off_t3(t, V, R[idx], fs) if kernel is None else qt[:, 2]
    if t_off:
        v = np.full(len(out), np.nan)
        v[idx] = to
        out["t_T_off_t3"] = v
    if p:
        qon = out["t_Q_on"].to_numpy(float)[idx] if "t_Q_on" in out else np.full(len(idx), np.nan)
        prev = np.r_[np.nan, to[:-1]]
        pw = kernel.p_bounds(t, V, qon, prev[:len(qon)], fs, M3_F) if kernel is not None else \
            np.array([p_wave_m3(t, V, q, pr, fs) for q, pr in zip(qon, prev)], float).reshape(-1, 3)
        for col, j in (("t_P_on_m3", 0), ("t_P_peak_m3", 1), ("t_P_off_m3", 2)):
            v = np.full(len(out), np.nan)
            v[idx] = pw[:, j]
            out[col] = v
        v = np.full(len(out), np.nan)
        v[idx] = p_similarity(t, V, qon, fs)
        out["P_sim_m3"] = v
        out["P_confirmed_m3"] = np.isfinite(out["t_P_peak_m3"].to_numpy(float)) & (v >= P_SIM_MIN)
    out.attrs["global_boundaries_vcg"] = tuple(vcg_cols)
    return out
