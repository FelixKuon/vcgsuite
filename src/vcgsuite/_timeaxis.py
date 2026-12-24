"""Zeitachse: ergebnisgleiche, schnelle Varianten der Ganzsignal-Operationen, die je Schlag aufgerufen werden.

Annotation und Merkmale fragen je Schlag (und je Suchfenster) die Zeitachse des ganzen Signals ab: nächster Abtastpunkt
(``argmin(|t - x|)``), Zeilen in einem Zeitfenster (Maske über alle Zeilen) und der Median der Zeitschritte. Jede dieser
Operationen kostet O(n); je Schlag aufgerufen wird die Laufzeit quadratisch in der Aufnahmedauer (bis 0.3.0: 10 min
EASI etwa 1 min, 20 min etwa 3 min). Die Funktionen hier nutzen, dass die Zeitachse aufsteigend ist: ``searchsorted`` statt
Vergleich mit allen Werten; was nur von der Zeitachse abhängt, wird je Zeitachse einmal berechnet und gemerkt.
Ist die Zeitachse nicht aufsteigend oder enthält sie NaN, rechnen sie über das ganze Signal.

**Toleranz (seit 0.5.0).** Zeiten sind Vielfache von 1/fs mit Rundungsfehlern um 1e-12 s, die von Länge und Nullpunkt der Zeitachse abhängen.
Fenstergrenzen und Marken fallen oft genau auf einen Abtastpunkt oder genau zwischen zwei. Damit dieselben Herzschläge überall dieselben Zahlen
geben, gelten Zeiten, die sich um höchstens `EDGE_S` unterscheiden, als gleich, und Dauern werden mit `samples` in Abtastpunkte umgerechnet.

Gemerkt wird am speicherbesitzenden Array (Ende der ``.base``-Kette), zusammen mit Adresse, Form, Schrittweite, Datentyp
sowie erstem und letztem Wert des Ausschnitts. Neue Ansichten derselben Spalte (pandas 3 liefert bei jedem Zugriff
eine) finden den Eintrag; ein anderes oder freigegebenes Array nicht. Annahme: eine Zeitachse wird nicht an Ort und
Stelle verändert, solange sie lebt (vcgsuite tut das nie).
"""

from __future__ import annotations

import weakref
from typing import Callable

import numpy as np
import pandas as pd

_CACHE: dict = {}          # id(speicherbesitzendes Array) -> (weakref, {(Name, Ausschnitt): Wert})
_CACHE_PER_ARRAY = 64      # viele Ausschnitte desselben Arrays: Liste klein halten
_LAST: tuple = (lambda: None, False)   # (schwacher Verweis, aufsteigend?) des zuletzt geprüften Arrays: spart die Schlüsselbildung je Aufruf


def _memo(t: np.ndarray, name: str, fn: Callable[[np.ndarray], object]):
    """`fn(t)` je Zeitachse (und Ausschnitt) nur einmal berechnen, siehe Modulbeschreibung."""
    root = t
    while isinstance(root.base, np.ndarray):
        root = root.base
    key = (name, t.__array_interface__['data'][0], t.shape, t.strides, t.dtype.str, t[[0, -1]].tobytes())
    entry = _CACHE.get(id(root))
    if entry is not None and entry[0]() is not root:
        entry = None
    if entry is not None and key in entry[1]:
        return entry[1][key]
    val = fn(t)
    if entry is None:
        i = id(root)
        try:
            entry = (weakref.ref(root, lambda _r, i=i: _CACHE.pop(i, None)), {})
        except TypeError:                                  # kein schwacher Verweis möglich: nicht merken
            return val
        _CACHE[i] = entry
    if len(entry[1]) >= _CACHE_PER_ARRAY:
        entry[1].clear()
    entry[1][key] = val
    return val


def ascending(t: np.ndarray) -> bool:
    """`t` (1D) aufsteigend (gleiche Werte erlaubt) und ohne NaN? Je Zeitachse einmal geprüft."""
    global _LAST
    last = _LAST
    if last[0]() is t:
        return last[1]
    t = np.asarray(t)
    if t.ndim != 1:
        return False
    if len(t) < 2:
        return not bool(np.isnan(t).any()) if t.dtype.kind == 'f' else True
    val = _memo(t, 'ascending', lambda a: bool(np.all(a[1:] >= a[:-1])))
    _LAST = (weakref.ref(t), val)
    return val


def median_dt(t: np.ndarray) -> float:
    """``float(np.median(np.diff(t)))``, je Zeitachse einmal berechnet (derselbe Wert)."""
    t = np.asarray(t)
    if t.ndim != 1 or len(t) < 2:
        return float(np.median(np.diff(t)))
    return _memo(t, 'median_dt', lambda a: float(np.median(np.diff(a))))


EDGE_S = 1e-6          # Toleranz von Fenstergrenzen: ein Abtastpunkt genau auf der Grenze gehört immer dazu


def samples(ms: float, dt: float, truncate: bool = False) -> int:
    """`ms` Millisekunden in Abtastpunkten, unabhängig von Rundungsfehlern in `dt`.

    `dt` ist der Median der Zeitschritte und weicht je nach Länge und Beginn der Aufnahme um bis zu ~1e-11 s vom Sollwert ab. ``int(20 ms / dt)``
    ergab bei 250 Hz deshalb mal 5, mal 4 Punkte, ``round(30 ms / dt)`` mal 8, mal 7. Hier zählt der auf 1e-4 gerundete Quotient (dann wie
    bisher: `truncate` abschneiden, sonst runden, halbe zur geraden Zahl)."""
    q = round(ms / 1000.0 / dt, 4)
    return int(q) if truncate else int(round(q))


def first_index(t: np.ndarray, x):
    """Index des ersten Abtastpunkts mit ``t >= x`` (Zahl oder Array); ein Punkt höchstens `EDGE_S` davor zählt als gleich."""
    return np.searchsorted(t, np.asarray(x, float) - EDGE_S)


def nearest_index(t_sec: float, t: np.ndarray) -> int:
    """Index des nächsten Abtastpunkts; bei Gleichstand (Abstände bis auf `EDGE_S` gleich) der erste.

    Gleichstand ist häufig: Der Median einer geraden Zahl von Stimmen liegt oft genau zwischen zwei Abtastpunkten, und ohne Toleranz entschiede
    das Rundungsrauschen der Zeitachse. Aufsteigende Zeitachse und endliches `t_sec`: ``searchsorted`` (O(log n)), sonst das ganze Signal."""
    a = np.asarray(t)
    n = len(a) if a.ndim == 1 else 0
    if n >= 2 and np.isfinite(t_sec) and ascending(a):
        x, at = float(t_sec), a.item                        # einzelne Zahlen statt Arrays: schneller
        j = int(a.searchsorted(x, side='left'))
        best = min(abs(at(k) - x) for k in (j - 1, j) if 0 <= k < n)
        k = min(j, n - 1)
        while k > 0 and abs(at(k - 1) - x) <= best + EDGE_S:
            k -= 1
        return k
    d = np.abs(a - t_sec)
    k = int(np.argmin(d))
    return k if not np.isfinite(d[k]) else int(np.flatnonzero(d <= d[k] + EDGE_S)[0])


def time_index(t: np.ndarray, t0: float, t1: float, right_closed: bool = True):
    """Index (Slice, sonst Maske) der Abtastpunkte mit ``t0 <= t <= t1`` (``right_closed=False``: ``< t1``), Grenzen mit Toleranz `EDGE_S`."""
    a, b = t0 - EDGE_S, t1 + (EDGE_S if right_closed else -EDGE_S)
    if np.isfinite(t0) and np.isfinite(t1) and ascending(t):
        i0 = int(t.searchsorted(a, side='left'))
        return slice(i0, max(i0, int(t.searchsorted(b, side='right' if right_closed else 'left'))))
    return (t >= a) & ((t <= b) if right_closed else (t < b))


def values_between(t: np.ndarray, t0: float, t1: float) -> np.ndarray:
    """Abtastzeiten in ``[t0, t1]``, siehe `time_index`."""
    return t[time_index(t, t0, t1)]


def time_rows(df: pd.DataFrame, t0: float, t1: float, right_closed: bool = True) -> pd.DataFrame:
    """Zeilen mit ``t0 <= Time <= t1`` (``right_closed=False``: ``< t1``) in Originalreihenfolge, siehe `time_index`."""
    i = time_index(df['Time'].to_numpy(), t0, t1, right_closed)
    return df.iloc[i] if isinstance(i, slice) else df[i]
