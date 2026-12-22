"""Zeitachse: ergebnisgleiche, schnelle Varianten der Ganzsignal-Operationen, die je Schlag aufgerufen werden.

Annotation und Merkmale fragen je Schlag (und je Suchfenster) die Zeitachse des ganzen Signals ab: nächster Abtastpunkt
(``argmin(|t - x|)``), Zeilen in einem Zeitfenster (Maske über alle Zeilen) und der Median der Zeitschritte. Jede dieser
Operationen kostet O(n); je Schlag aufgerufen wird die Laufzeit quadratisch in der Aufnahmedauer (bis 0.3.0: 10 min
EASI etwa 1 min, 20 min etwa 3 min). Die Funktionen hier liefern **dieselben Werte** (gleiche Indizes, gleiche Zeilen,
gleicher Median bis aufs Bit), nutzen aber, dass die Zeitachse aufsteigend ist: ``searchsorted`` statt Vergleich mit
allen Werten, und Ergebnisse, die nur von der Zeitachse abhängen, werden je Zeitachse einmal berechnet und gemerkt.
Ist die Zeitachse nicht aufsteigend oder enthält sie NaN, rechnen sie wie bisher über das ganze Signal.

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


def nearest_index(t_sec: float, t: np.ndarray) -> int:
    """Index des nächsten Abtastpunkts: ``int(np.argmin(np.abs(t - t_sec)))``, bei Gleichstand der erste.

    Aufsteigende Zeitachse und endliches `t_sec`: ``searchsorted`` und Vergleich der Nachbarn mit derselben Rechnung
    ``|t - t_sec|`` (gleiches Ergebnis, O(log n)). Sonst ``argmin`` über das ganze Signal."""
    a = np.asarray(t)
    n = len(a) if a.ndim == 1 else 0
    if n >= 2 and np.isfinite(t_sec) and ascending(a):
        j = int(a.searchsorted(t_sec, side='left'))
        if a.dtype == np.float64:                           # dieselbe Rechnung mit einzelnen Zahlen statt Arrays
            x, at = float(t_sec), a.item
            k = 0 if j <= 0 else n - 1 if j >= n else j - 1 if abs(at(j - 1) - x) <= abs(at(j) - x) else j
            while k > 0 and abs(at(k - 1) - x) == abs(at(k) - x):
                k -= 1
            return k
        if j <= 0:
            k = 0
        elif j >= n:
            k = n - 1
        else:
            d = np.abs(a[j - 1:j + 1] - t_sec)
            k = j - 1 if d[0] <= d[1] else j
        while k > 0 and np.abs(a[k - 1:k + 1] - t_sec)[0] == np.abs(a[k:k + 1] - t_sec)[0]:
            k -= 1                                          # gleicher Abstand weiter links: argmin nimmt den ersten
        return k
    return int(np.argmin(np.abs(t - t_sec)))


def values_between(t: np.ndarray, t0: float, t1: float) -> np.ndarray:
    """``t[(t >= t0) & (t <= t1)]``; aufsteigend und endliche Grenzen: per ``searchsorted`` (dieselben Werte)."""
    if np.isfinite(t0) and np.isfinite(t1) and ascending(t):
        i0 = int(np.searchsorted(t, t0, side='left'))
        i1 = int(np.searchsorted(t, t1, side='right'))
        return t[i0:max(i0, i1)]
    return t[(t >= t0) & (t <= t1)]


def time_index(t: np.ndarray, t0: float, t1: float, right_closed: bool = True):
    """Index (Slice, sonst Maske) der Abtastpunkte mit ``t0 <= t <= t1`` (``right_closed=False``: ``< t1``), dieselben wie in `time_rows`."""
    if np.isfinite(t0) and np.isfinite(t1) and ascending(t):
        i0 = int(t.searchsorted(t0, side='left'))
        return slice(i0, max(i0, int(t.searchsorted(t1, side='right' if right_closed else 'left'))))
    return (t >= t0) & ((t <= t1) if right_closed else (t < t1))


def time_rows(df: pd.DataFrame, t0: float, t1: float, right_closed: bool = True) -> pd.DataFrame:
    """Zeilen mit ``t0 <= Time <= t1`` (``right_closed=False``: ``< t1``) in Originalreihenfolge: dieselben Zeilen wie
    die Maske ``(df.Time >= t0) & (df.Time <= t1)``. Aufsteigende Zeit und endliche Grenzen: per ``searchsorted``
    (``df.iloc``), sonst die Maske."""
    t = df['Time'].to_numpy()
    if np.isfinite(t0) and np.isfinite(t1) and ascending(t):
        i0 = int(np.searchsorted(t, t0, side='left'))
        i1 = int(np.searchsorted(t, t1, side='right' if right_closed else 'left'))
        return df.iloc[i0:max(i0, i1)]
    tt = df['Time']
    return df[(tt >= t0) & ((tt <= t1) if right_closed else (tt < t1))]
