"""Flachstes Fenster (kleinste 3D-Weglänge) für viele Suchbereiche auf einmal; genutzt von Grundlinie D und M3."""

from __future__ import annotations

import numpy as np

from ._timeaxis import first_index

_ROWS = 200_000          # so viele Kandidatenfenster höchstens gleichzeitig (Arbeitsspeicher bei langen Aufnahmen)


def flattest_starts(t: np.ndarray, V: np.ndarray, starts: list, width: float, min_samples: int = 3) -> np.ndarray:
    """Je Eintrag von `starts` (aufsteigende Startzeiten in s) der Start des Fensters `[s, s + width)` mit der kleinsten 3D-Weglänge.

    Bei Gleichstand der früheste; NaN, wenn kein Fenster `min_samples` Abtastpunkte hat. Fenster gleicher Länge werden gemeinsam
    summiert, zeilenweise und damit in derselben Reihenfolge wie einzeln: dieselben Werte bis aufs Bit."""
    out = np.full(len(starts), np.nan)
    n_per = np.array([len(s) for s in starts], int)
    if n_per.sum() == 0:
        return out
    s0 = np.concatenate([np.asarray(s, float) for s in starts])
    i0, i1 = first_index(t, s0), first_index(t, s0 + width)
    step = np.linalg.norm(np.diff(V, axis=0), axis=1)
    n = i1 - i0
    path = np.full(len(s0), np.inf)
    for m in np.unique(n[n >= min_samples]):
        rows = np.flatnonzero(n == m)
        off = np.arange(m - 1)
        for a in range(0, len(rows), _ROWS):
            r = rows[a:a + _ROWS]
            path[r] = step[i0[r][:, None] + off].sum(axis=1)
    path[np.isnan(path)] = np.inf
    end = np.cumsum(n_per)
    for k in np.flatnonzero(n_per):
        a = end[k] - n_per[k]
        j = a + int(path[a:end[k]].argmin())
        if path[j] < np.inf:
            out[k] = s0[j]
    return out
