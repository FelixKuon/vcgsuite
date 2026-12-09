"""Auswertung von Wellengrenzen gegen eine Referenz, die je Ableitung markiert ist (z. B. LUDB).

Bündelt die Auswerteprotokolle einer LUDB-Validierung in einer Form, die jeder Detektor nutzen kann. Alle Zeiten
sind **ganze Abtastpunkte**; Schwellen werden ganzzahlig verglichen (keine Gleitkomma-Mehrdeutigkeit bei Abständen von genau δ).

Protokolle für den Lokalisierungsfehler:
- ``per_lead``: jede Ableitung einzeln, 1:1-Zuordnung im Toleranzfenster (Se, PPV, F1 und Fehler).
- ``nearest_lead``: Fehler zur jeweils nächstgelegenen Ableitungsmarke (verdeckt die Uneinigkeit der Referenz).
- ``global``: Fehler zur globalen Grenze (früheste/späteste Ableitungsmarke mit ≥ n weiteren innerhalb δ; Spitzen: Median).
Dazu der **Trivial-Detektor** (fester Abstand zur R-Zacke) als Boden, den jede Kennzahl unterschreiten muss.

Empfehlungen für Berichte: nur im annotierten Bereich werten; Toleranz als ±Wert angeben (±75 und ±150 ms); Fehler je Ableitung
*und* gegen die globale Grenze; Trivial-Detektor mitberichten; die Referenzregel (n, δ) variieren und als Spanne berichten.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

WAVES = ("P_on", "P_peak", "P_off", "QRS_on", "R_peak", "QRS_off", "T_on", "T_peak", "T_off")


def beat_references(gt: dict, cluster_samples: int) -> np.ndarray:
    """Schlag-Referenzzeiten: R-Marken aller Ableitungen gepoolt und geclustert (Abstand ≤ ``cluster_samples``), Median je Cluster."""
    s = np.sort(np.concatenate([np.asarray(gt[ld]["R_peak"], int) for ld in gt] or [np.array([], int)]))
    if not len(s):
        return np.array([], float)
    groups, cur = [], [s[0]]
    for x in s[1:]:
        if x - cur[-1] <= cluster_samples:
            cur.append(x)
        else:
            groups.append(cur); cur = [x]
    groups.append(cur)
    return np.array([np.median(g) for g in groups], float)


def lead_times(gt: dict, refs: np.ndarray, k: int, wave: str, leads, fs: float) -> np.ndarray:
    """Schlagtreue Referenzmarken eines Schlags je Ableitung: QRS-Marker ±150 ms um die Schlagreferenz, T-Marker nur zwischen
    diesem und dem nächsten Schlag (die erste), P-Marker nur zwischen vorigem und diesem Schlag (die letzte)."""
    ref = refs[k]
    if wave in ("QRS_on", "R_peak", "QRS_off"):
        lo, hi, pick = ref - 0.150 * fs, ref + 0.150 * fs, "near"
    elif wave.startswith("T"):
        lo, hi, pick = ref, (refs[k + 1] if k + 1 < len(refs) else ref + 0.7 * fs), "first"
    else:
        lo, hi, pick = (refs[k - 1] if k > 0 else ref - 0.5 * fs), ref, "last"
    out = []
    for ld in leads:
        a = np.asarray(gt[ld][wave], int)
        s = a[(a > lo) & (a < hi)]
        if len(s):
            out.append(int(s[np.argmin(np.abs(s - ref))] if pick == "near" else s.min() if pick == "first" else s.max()))
    return np.asarray(out, int)


def global_reference(tv: np.ndarray, wave: str, n: int = 2, delta: int = 5) -> float:
    """Globale Grenze: früheste (Beginn) bzw. späteste (Ende) Marke mit ≥ n weiteren innerhalb ``delta`` Abtastpunkten; Spitzen und Rückfall: Median."""
    tv = np.asarray(tv, int)
    if not len(tv):
        return np.nan
    if wave.endswith("_on") or wave.endswith("_off"):
        order = np.sort(tv) if wave.endswith("_on") else np.sort(tv)[::-1]
        for t in order:
            if int(np.sum(np.abs(tv - t) <= delta)) - 1 >= n:
                return float(t)
    return float(np.median(tv))


def _match(gt: np.ndarray, det: np.ndarray, tol: int):
    gt, det = np.sort(gt), np.sort(det); used = np.zeros(len(det), bool); err = []; fn = 0
    for g in gt:
        d = np.abs(det - g); d = np.where(used, tol + 1, d)
        j = int(np.argmin(d)) if len(d) else -1
        if j >= 0 and d[j] <= tol:
            used[j] = True; err.append(int(det[j] - g))
        else:
            fn += 1
    return err, fn, int((~used).sum())


def evaluate_record(det: dict, gt: dict, fs: float, tol_ms: float = 75.0, waves=WAVES, leads=None,
                    restrict_to_annotated: bool = True, n: int = 2, delta_ms: float = 10.0) -> dict:
    """Ein Record. ``det``: wave → Abtastpunkte (eine globale Detektion je Schlag) oder wave → {Ableitung: Abtastpunkte}.
    ``gt``: Ableitung → wave → Abtastpunkte. Rückgabe je wave: tp, fn, fp und Fehlerlisten (ms) je Protokoll."""
    leads = list(leads or gt)
    tol = int(np.floor(tol_ms * fs / 1000 + 1e-9)); delta = int(round(delta_ms * fs / 1000))
    refs = beat_references(gt, int(round(0.1 * fs)))
    out = {}
    for w in waves:
        if w not in det:
            continue
        dw = det[w]
        per = (lambda ld: np.asarray(dw.get(ld, []), int)) if isinstance(dw, dict) else (lambda ld: np.asarray(dw, int))
        alld = np.concatenate([np.asarray(v, int) for v in dw.values()]) if isinstance(dw, dict) else np.asarray(dw, int)
        r = dict(tp=0, fn=0, fp=0, per_lead=[], nearest_lead=[], global_=[], n_beats=0)
        for ld in leads:
            g = np.asarray(gt[ld][w], int); d = per(ld)
            if restrict_to_annotated:
                d = d[(d >= g.min() - tol) & (d <= g.max() + tol)] if len(g) else d[:0]
            e, fn, fp = _match(g, d, tol); r["tp"] += len(e); r["fn"] += fn; r["fp"] += fp; r["per_lead"] += e
        for k in range(len(refs)):
            tv = lead_times(gt, refs, k, w, leads, fs)
            if len(tv) < 2:
                continue
            r["n_beats"] += 1
            c = alld[np.abs(alld - np.median(tv)) <= tol]
            if len(c):
                dd = np.median(c); r["nearest_lead"].append(float(dd - tv[np.argmin(np.abs(tv - dd))]))
            gr = global_reference(tv, w, n, delta)
            c = alld[np.abs(alld - gr) <= tol]
            if len(c):
                r["global_"].append(float(np.median(c) - gr))
        for p in ("per_lead", "nearest_lead", "global_"):
            r[p] = [x * 1000.0 / fs for x in r[p]]
        out[w] = r
    return out


def summarize(records: dict) -> pd.DataFrame:
    """``records``: record-id → Ergebnis von `evaluate_record`. Je wave: Se, PPV, F1 (per_lead) und je Protokoll m, σ_all, σ_rec
    (Mittel der SD je Record, Emrichs Definition), Anteil |Fehler| ≤ 10/20 ms, Trefferquote."""
    rows = []
    waves = sorted({w for r in records.values() for w in r}, key=lambda w: WAVES.index(w) if w in WAVES else 99)
    for w in waves:
        R = [r[w] for r in records.values() if w in r]
        tp, fn, fp, nb = (sum(x[k] for x in R) for k in ("tp", "fn", "fp", "n_beats"))
        row = dict(wave=w, Se=100 * tp / (tp + fn) if tp + fn else np.nan, PPV=100 * tp / (tp + fp) if tp + fp else np.nan,
                   F1=100 * 2 * tp / (2 * tp + fn + fp) if tp else np.nan)
        for p, lab in (("per_lead", "PL"), ("nearest_lead", "NL"), ("global_", "GL")):
            a = np.concatenate([np.asarray(x[p], float) for x in R] or [np.array([])])
            sds = [np.std(x[p], ddof=1) for x in R if len(x[p]) >= 2]
            row.update({f"{lab}_m": a.mean() if len(a) else np.nan, f"{lab}_sd_all": a.std(ddof=1) if len(a) > 1 else np.nan,
                        f"{lab}_sd_rec": float(np.mean(sds)) if sds else np.nan,
                        f"{lab}_w10": 100 * np.mean(np.abs(a) <= 10) if len(a) else np.nan,
                        f"{lab}_w20": 100 * np.mean(np.abs(a) <= 20) if len(a) else np.nan})
            if p != "per_lead":
                row[f"{lab}_hit"] = 100 * len(a) / nb if nb else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def fit_trivial_offsets(records: dict, r_peaks: dict, fs: float, waves=WAVES) -> dict:
    """Trivial-Detektor anpassen: je wave der Median von (Median der Ableitungsmarken − R) über alle Schläge.
    ``records``: id → gt (Ableitung → wave → Abtastpunkte); ``r_peaks``: id → R-Zacken (Abtastpunkte)."""
    off = {w: [] for w in waves}
    for rid, gt in records.items():
        refs = beat_references(gt, int(round(0.1 * fs))); R = np.asarray(r_peaks[rid], float)
        for k, ref in enumerate(refs):
            if not len(R):
                continue
            j = int(np.argmin(np.abs(R - ref)))
            if abs(R[j] - ref) > 0.1 * fs:
                continue
            for w in waves:
                tv = lead_times(gt, refs, k, w, list(gt), fs)
                if len(tv) >= 2:
                    off[w].append(np.median(tv) - R[j])
    return {w: int(round(np.median(v))) for w, v in off.items() if v}


def trivial_detector(r_peaks, offsets: dict) -> dict:
    """Trivial-Detektor: jeder Punkt in festem Abstand (Abtastpunkte) zur R-Zacke — keine Detektion, nur ein Boden für Kennzahlen."""
    R = np.asarray(r_peaks, int)
    return {w: R + o for w, o in offsets.items()}
