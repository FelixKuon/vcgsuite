# ══════════════════════════════════════════════════════════════════════════
#  VCG-RICHTUNGEN  –  frühe/späte Schleife in QRS und T, Terminalvektoren, Geschwindigkeiten (eingeführt 2026-10-13)
#
#  Erweitert vcg_morph.py um Merkmale, die für CD (Schenkelblock: Endteil des QRS), STTC (T-Schleife früh/spät) und HYP (Spannung)
#  gebraucht werden. Alle Größen gegen die Grundlinie D (baseline.py); ohne gültiges D-Fenster bleiben die Spalten NaN.
#  T-Ende: signalbasiert (erste Zeit nach der T-Spitze mit |V-b| <= 10 % der Spitze, gedeckelt bei `T_off`), weil `T_off` der Bibliothek
#  auf LUDB im Mittel um ~110 ms zu spät liegt. Präfix `VD_`. Literatur: treskes2015, cruces2016, goernig2015, correa2016, waks2015, yang2012.
# ══════════════════════════════════════════════════════════════════════════

from __future__ import annotations

import numpy as np
import pandas as pd

from .baseline import baseline_d_windows, previous_t_off, _column
from .vcg_morph import _ang
from ._shared import beat_rows, safe, t2idx, median_dt

from ..._timeaxis import samples
from ..._compat import trapezoid as _TRAPZ
TERM_MS = (10, 20, 30, 40, 50, 60)
TERM_UNIT_MS = (20, 40, 60)
T_FINE_MS = (20, 40, 60)
SPEED_FRAC = 0.15
T_END_FRAC = 0.10
OMEGA_MIN_FRAC = 0.10


def _inner_peak(x: np.ndarray) -> int | None:
    """Höchstes inneres lokales Maximum (bei Gleichstand das erste), ohne die zwei Randpunkte; None, wenn es keines gibt."""
    m = x[2:-2]
    i = np.flatnonzero((m > x[1:-3]) & (m >= x[3:-1])) + 2 if len(x) > 4 else ()
    return int(i[np.argmax(x[i])]) if len(i) else None


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 0 else np.full(3, np.nan)


def _az_el(v: np.ndarray):
    n = np.linalg.norm(v)
    if not n > 0:
        return np.nan, np.nan
    return float(np.degrees(np.arctan2(v[1], v[0]))), float(np.degrees(np.arcsin(np.clip(v[2] / n, -1, 1))))


def _add_vec(rec: dict, tag: str, v: np.ndarray, comps: bool = True, ang_to: dict | None = None):
    rec[f'VD_{tag}_mag'] = float(np.linalg.norm(v))
    if comps:
        u = _unit(v)
        rec.update({f'VD_{tag}_ux': u[0], f'VD_{tag}_uy': u[1], f'VD_{tag}_uz': u[2]})
    for k, ref in (ang_to or {}).items():
        rec[f'VD_{tag}_ang_{k}'] = _ang(v, ref)


def _plane_hull(seg: np.ndarray):
    """Fläche und Umfang der in die beste Ebene projizierten Schleife (konvexe Hülle in 2D)."""
    try:
        from scipy.spatial import ConvexHull
        c = seg - seg.mean(axis=0)
        _, _, Vt = np.linalg.svd(c, full_matrices=False)
        p = c @ Vt[:2].T
        h = ConvexHull(p)
        return float(h.volume), float(h.area)               # 2D: volume = Fläche, area = Umfang
    except Exception:
        return np.nan, np.nan


def _beat(vcg, t, row, b, kind, dt):
    rec: dict = {}
    qon, soff, ton, toff, rpk = (safe(row, 't_Q_on'), safe(row, 't_S_off'), safe(row, 't_T_on'), safe(row, 't_T_off'), safe(row, 't_R_peak+'))
    if not np.isfinite(soff):
        soff = safe(row, 't_Q_off')
    if not (np.isfinite(qon) and np.isfinite(soff) and soff > qon):
        return rec
    i0, i1 = t2idx(qon, t), t2idx(soff, t)
    q = vcg[i0:i1 + 1] - b
    if len(q) < 8:
        return rec
    k = lambda ms: samples(ms, dt)
    mag = np.linalg.norm(q, axis=1)
    qpk = q[int(np.argmax(mag))]
    az, el = _az_el(qpk)
    u = _unit(qpk)
    rec.update({'VD_qpk_mag': float(mag.max()), 'VD_qpk_ux': u[0], 'VD_qpk_uy': u[1], 'VD_qpk_uz': u[2], 'VD_qpk_az': az, 'VD_qpk_el': el,
                'VD_qpk_sx': float(np.sign(qpk[0])), 'VD_qpk_sy': float(np.sign(qpk[1])), 'VD_qpk_sz': float(np.sign(qpk[2]))})
    init40 = q[min(k(40), len(q) - 1)] - q[0]
    for ms in TERM_MS:
        d = vcg[i1] - vcg[max(i1 - k(ms), i0)]
        _add_vec(rec, f'term{ms}', d, comps=ms in TERM_UNIT_MS, ang_to={'qpk': qpk})
    t40 = vcg[i1] - vcg[max(i1 - k(40), i0)]
    rec['VD_term_init_ang'] = _ang(init40, t40)
    step = np.linalg.norm(np.diff(q, axis=0), axis=1)
    L = float(step.sum())
    if L > 0:
        n4 = max(len(step) // 4, 1)
        rec['VD_late_path_frac'] = float(step[-n4:].sum() / L)
        rec['VD_term_speed_ratio'] = float(step[-max(k(30), 1):].mean() / (step.max() + 1e-12))
    # HYP / Spannung
    for c, ax in enumerate('xyz'):
        rec[f'VD_q{ax}_max'], rec[f'VD_q{ax}_min'] = float(q[:, c].max()), float(q[:, c].min())
    rec['VD_q_ext_sum'] = float(sum(abs(rec[f'VD_q{a}_max']) + abs(rec[f'VD_q{a}_min']) for a in 'xyz'))
    tq = t[i0:i1 + 1]
    qint = np.array([_TRAPZ(q[:, c], tq) for c in range(3)])
    rec['VD_qint_mag'] = float(np.linalg.norm(qint))
    rec['VD_qrs_energy'] = float(_TRAPZ((q ** 2).sum(axis=1), tq))
    rec['VD_qplane_area'], rec['VD_qplane_perim'] = _plane_hull(q)
    if rec['VD_qplane_perim'] and np.isfinite(rec['VD_qplane_perim']) and rec['VD_qplane_perim'] > 0:
        rec['VD_qplane_ratio'] = rec['VD_qplane_area'] / rec['VD_qplane_perim']
    # geschwindigkeitsbasierte QRS-Dauer um den R-Peak
    if np.isfinite(rpk):
        a, z = t2idx(rpk - 0.150, t), t2idx(rpk + 0.150, t)
        sp = np.linalg.norm(np.diff(vcg[a:z + 1], axis=0), axis=1) / dt
        if len(sp) > 10 and sp.max() > 0:
            idx = np.flatnonzero(sp > SPEED_FRAC * sp.max())
            on, off = t[a + idx[0]] - rpk, t[a + idx[-1]] - rpk
            rec.update({'VD_qrs_sp_on_ms': float(on * 1000), 'VD_qrs_sp_off_ms': float(off * 1000), 'VD_qrs_dur_sp_ms': float((off - on) * 1000)})
        rec['VD_vmax_qrs'] = float(np.linalg.norm(np.diff(vcg[i0:i1 + 1], axis=0), axis=1).max() / dt)
        ur = _unit_rows(q)
        om = np.degrees(np.arccos(np.clip((ur[:-1] * ur[1:]).sum(axis=1), -1, 1))) / dt
        ok = (mag[:-1] > OMEGA_MIN_FRAC * mag.max()) & np.isfinite(om)
        if ok.any():
            rec['VD_omega_max_qrs'] = float(om[ok].max())
    # ── T-Schleife mit signalbasiertem Ende ──
    j0 = t2idx(soff + 0.060, t)
    jmax = t2idx(toff, t) if np.isfinite(toff) and toff > soff + 0.12 else min(j0 + k(380), len(vcg) - 1)
    jmax = min(jmax, j0 + k(450), len(vcg) - 1)
    if jmax - j0 < k(60):
        return rec
    tm_raw = np.linalg.norm(vcg[j0:jmax + 1] - b, axis=1)
    w = max(k(15), 1)
    tm = np.convolve(tm_raw, np.ones(w) / w, mode='same')
    ip = _inner_peak(tm)                                                    # nur innere Gipfel, kein Randmaximum
    if ip is None:
        return rec
    jp = j0 + ip; tmag = float(tm_raw[max(ip - w, 0):ip + w + 1].max())
    after = np.flatnonzero(tm[ip:] <= T_END_FRAC * tmag)
    je = jp + (int(after[0]) if len(after) else (jmax - jp))
    js = t2idx(ton, t) if np.isfinite(ton) and t2idx(ton, t) < jp else j0
    if je - jp < 4 or jp - js < 4:
        return rec
    tseg = vcg[js:je + 1] - b
    tpk = vcg[jp] - b
    az, el = _az_el(tpk)
    u = _unit(tpk)
    rec.update({'VD_tpk_mag': tmag, 'VD_tpk_ux': u[0], 'VD_tpk_uy': u[1], 'VD_tpk_uz': u[2], 'VD_tpk_az': az, 'VD_tpk_el': el,
                'VD_tpk_sx': float(np.sign(tpk[0])), 'VD_tpk_sy': float(np.sign(tpk[1])), 'VD_tpk_sz': float(np.sign(tpk[2])),
                'VD_tpk_rel_ms': float((t[jp] - soff) * 1000), 'VD_tpk_qpk_ang': _ang(tpk, qpk), 'VD_t_dur_sig_ms': float((t[je] - t[js]) * 1000)})
    early, late = vcg[jp] - vcg[js], vcg[je] - vcg[jp]
    _add_vec(rec, 'tE', early, ang_to={'tpk': tpk})
    _add_vec(rec, 'tL', late, ang_to={'tpk': tpk})
    rec['VD_tEL_ang'] = _ang(early, late)
    pe = float(np.linalg.norm(np.diff(vcg[js:jp + 1], axis=0), axis=1).sum()); pl = float(np.linalg.norm(np.diff(vcg[jp:je + 1], axis=0), axis=1).sum())
    rec['VD_t_early_late_path'] = pe / (pl + 1e-12)
    for ms in T_FINE_MS:
        _add_vec(rec, f'ti{ms}', vcg[min(js + k(ms), je)] - vcg[js], comps=ms == 40, ang_to={'tpk': tpk})
        _add_vec(rec, f'te{ms}', vcg[je] - vcg[max(je - k(ms), js)], comps=ms == 40, ang_to={'tpk': tpk})
    if len(tseg) >= 6:
        c = tseg - tseg.mean(axis=0)
        s = np.linalg.svd(c, compute_uv=False)
        rec['VD_teigenv'] = float(s[1] ** 2 / (s[0] ** 2 + 1e-12))
        _, _, Vt = np.linalg.svd(c, full_matrices=False)
        rec['VD_tavplan'] = float(np.abs(c @ Vt[2]).mean() / (tmag + 1e-12))
    rec['VD_vmax_t'] = float(np.linalg.norm(np.diff(vcg[js:je + 1], axis=0), axis=1).max() / dt)
    ut = _unit_rows(tseg)
    omt = np.degrees(np.arccos(np.clip((ut[:-1] * ut[1:]).sum(axis=1), -1, 1))) / dt
    okt = (np.linalg.norm(tseg[:-1], axis=1) > OMEGA_MIN_FRAC * tmag) & np.isfinite(omt)
    if okt.any():
        rec['VD_omega_max_t'], rec['VD_omega_mean_t'] = float(omt[okt].max()), float(omt[okt].mean())
    # VG-Richtung: QRS-Integral + ST-T-Integral bis zum signalbasierten T-Ende
    j_all = vcg[i0:je + 1] - b
    vg = np.array([_TRAPZ(j_all[:, c], t[i0:je + 1]) for c in range(3)])
    rec['VD_vg_az'], rec['VD_vg_el'] = _az_el(vg)
    rec['_qpk'], rec['_tpk'] = qpk, tpk                                     # für Schlag-zu-Schlag (entfernt in compute_vcg_dir_features)
    return rec


def _unit_rows(a: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(a, axis=1, keepdims=True)
    return np.where(n > 0, a / np.where(n > 0, n, 1), np.nan)


def compute_vcg_dir_features(df_analysis: pd.DataFrame, df_annotations: pd.DataFrame) -> pd.DataFrame:
    """Schlagweise `VD_*`-Merkmale. `df_analysis`: Time, X, Y, Z (+ Kinematikspalten für die Grundlinie D)."""
    vcg = df_analysis[['X', 'Y', 'Z']].to_numpy(dtype=float)
    t = df_analysis['Time'].to_numpy(dtype=float)
    dt = float(np.median(np.diff(t)))
    ann = df_annotations.sort_values('beat_id').reset_index(drop=True)
    windows = baseline_d_windows(df_analysis, _column(ann, 't_Q_on'), previous_t_off(ann))
    recs = []
    for row, w in zip(beat_rows(ann), windows):
        rec = {'beat_id': int(row['beat_id'])}
        if w is not None:
            b = vcg[t2idx(w[0], t):t2idx(w[1], t)].mean(axis=0)
            rec.update(_beat(vcg, t, row, b, float(w[2]), dt))
        recs.append(rec)
    df = pd.DataFrame(recs)
    # Schlag-zu-Schlag-Winkel (Waks: TT'), nur zwischen unmittelbar aufeinanderfolgenden Schlägen mit Vektor
    for src, name in (('_tpk', 'VD_tt_ang'), ('_qpk', 'VD_qq_ang')):
        vec = df[src] if src in df else pd.Series(np.nan, index=df.index)      # kein Schlag mit Grundlinie D (schneller Rhythmus): NaN wie im Rust-Kern
        df[name] = [_ang(a, b) if isinstance(a, np.ndarray) and isinstance(b, np.ndarray) else np.nan for a, b in zip(vec, vec.shift(1))]
    return df.drop(columns=[c for c in ('_qpk', '_tpk') if c in df.columns])


def signal_t_end(vcg: np.ndarray, t: np.ndarray, soff: float, toff: float, b: np.ndarray, dt: float | None = None) -> float:
    """Signalbasiertes T-Ende (absolute Zeit in s) eines Schlags: erste Zeit nach dem inneren T-Gipfel von |V − b| (15 ms geglättet), an der der Betrag
    auf ≤ 10 % der T-Spitze fällt; gedeckelt bei `toff` (Bibliotheks-T_off, liegt ~110 ms zu spät) bzw. 450 ms nach S_off. Gleiche Logik wie in `compute_vcg_dir_features`;
    NaN, wenn kein innerer Gipfel gefunden wird."""
    dt = median_dt(t) if dt is None else dt
    k = lambda ms: samples(ms, dt)
    if not np.isfinite(soff):
        return np.nan
    j0 = t2idx(soff + 0.060, t)
    jmax = t2idx(toff, t) if np.isfinite(toff) and toff > soff + 0.12 else min(j0 + k(380), len(vcg) - 1)
    jmax = min(jmax, j0 + k(450), len(vcg) - 1)
    if jmax - j0 < k(60):
        return np.nan
    tm_raw = np.linalg.norm(vcg[j0:jmax + 1] - b, axis=1)
    w = max(k(15), 1)
    tm = np.convolve(tm_raw, np.ones(w) / w, mode='same')
    ip = _inner_peak(tm)
    if ip is None:
        return np.nan
    tmag = float(tm_raw[max(ip - w, 0):ip + w + 1].max())
    after = np.flatnonzero(tm[ip:] <= T_END_FRAC * tmag)
    je = j0 + ip + (int(after[0]) if len(after) else (jmax - (j0 + ip)))
    return float(t[min(je, len(t) - 1)])
