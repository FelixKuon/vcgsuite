"""Konsens-Suche für viele Schläge auf einmal.

Rechnet dasselbe wie `detect_consensus` je Schlag (gleiche Fenster, gleiche Formeln, gleiche Zeitpunkte bis aufs Bit), aber nur die Merkmale, über
die abgestimmt wird, und alle Fenster gleicher Länge gemeinsam als 2D-Array. `detect_consensus` bleibt die Referenz (`tests/test_batch.py`).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .._timeaxis import EDGE_S, median_dt, samples
from ..kinematics.constants import HIERARCHICAL_STRATEGIES, HIERARCHICAL_WINDOWS, Q_OFF_OFFSET_S
from ..kinematics.frenet_serret import ensure_spherical, smooth

_ROWS = 4096             # so viele Schläge höchstens gleichzeitig (Zwischenspeicher)
_LOCAL_WINDOW_MS = 20.0  # Halbfenster der lokalen Streuung, wie in `extract_features`


class Signals:
    """Signalspalten als numpy-Arrays, beim ersten Zugriff geholt."""

    def __init__(self, df: pd.DataFrame):
        self._df = ensure_spherical(df)
        self._col: dict = {}
        self.t = self._df['Time'].to_numpy()
        self.dt = median_dt(self.t)

    def __getitem__(self, name: str) -> np.ndarray:
        if name not in self._col:
            self._col[name] = self._df[name].to_numpy().astype(float)
        return self._col[name]


def _local_std(x: np.ndarray, lw: int) -> np.ndarray:
    """`_local_stat(zeile, np.std, lw)` für jede Zeile."""
    n = x.shape[1]
    idx = np.arange(n)
    lo, hi = np.clip(idx - lw, 0, None), np.clip(idx + lw + 1, None, n)
    counts = (hi - lo).astype(float)
    x = x - x.mean(axis=1, keepdims=True)
    zero = np.zeros((len(x), 1))
    c1 = np.concatenate([zero, np.cumsum(x, axis=1)], axis=1)
    c2 = np.concatenate([zero, np.cumsum(x * x, axis=1)], axis=1)
    mean = (c1[:, hi] - c1[:, lo]) / counts
    return np.sqrt(np.clip((c2[:, hi] - c2[:, lo]) / counts - mean * mean, 0.0, None))


class _Window:
    """Merkmale eines Stapels gleich langer Fenster (Zeilen = Schläge); Formeln wie in `extract_features`."""

    def __init__(self, sig: Signals, idx: np.ndarray):
        self.sig, self.idx, self._mem = sig, idx, {}

    def raw(self, col: str) -> np.ndarray:
        if col not in self._mem:
            self._mem[col] = self.sig[col][self.idx]
        return self._mem[col]

    def sm(self, col: str) -> np.ndarray:
        key = (col, 'sm3')
        if key not in self._mem:
            self._mem[key] = smooth(self.raw(col), 3)          # gaussian_filter1d glättet entlang der letzten Achse
        return self._mem[key]

    def grad(self, x: np.ndarray) -> np.ndarray:
        return np.gradient(x, self.sig.dt, axis=1)

    def get(self, name: str) -> np.ndarray:
        if name in ('r_raw', 'V_abs_raw', 'A_abs_raw', 'Curvature_raw'):
            return self.raw(name[:-4])
        if name == 'CurvRadius_raw':
            return 1.0 / (self.raw('Curvature') + 1e-15)
        if name == 'Curvature_sm3':
            return self.sm('Curvature')
        if name == 'r_normalized':
            return self.raw('r') / (self.raw('r').max(axis=1, keepdims=True) + 1e-15)
        if name == 'r_rel':
            return self.raw('r') - self.raw('r').mean(axis=1, keepdims=True)
        if name == 'r_slope':
            return self.grad(self.sm('r'))
        if name in ('dA_abs_dt', 'dV_abs_dt', 'dCurvature_dt'):
            return self.grad(self.sm(name[1:-3]))
        if name == 'A_abs_lstd':
            return _local_std(self.sm('A_abs'), max(1, samples(_LOCAL_WINDOW_MS, self.sig.dt, truncate=True)))
        if name in ('dtheta_dt_raw', 'dphi_dt_raw'):
            return np.abs(self.grad(np.unwrap(self.raw(name[1:-7]), axis=1)))
        raise KeyError(name)


def _median(votes: np.ndarray) -> np.ndarray:
    """Median je Spalte ohne NaN; NaN, wenn keine Stimme übrig ist."""
    out = np.median(votes, axis=0)
    for k in np.flatnonzero(np.isnan(votes).any(axis=0)):
        v = votes[:, k]
        v = v[~np.isnan(v)]
        out[k] = np.median(v) if len(v) else np.nan
    return out


def consensus_batch(sig: Signals, anchors: np.ndarray, lo_ms, hi_ms, strategies: list) -> np.ndarray:
    """`detect_consensus(df, anker, lo_ms, hi_ms, strategies)[0]` für alle Anker. `lo_ms`/`hi_ms`: Zahl oder ein Wert je Anker."""
    anchors = np.asarray(anchors, float)
    out = np.full(len(anchors), np.nan)
    tlo, thi = anchors + np.asarray(lo_ms) / 1000.0 - EDGE_S, anchors + np.asarray(hi_ms) / 1000.0 + EDGE_S
    ok = np.isfinite(tlo) & np.isfinite(thi)
    i0 = np.searchsorted(sig.t, np.where(ok, tlo, 0.0), side='left')
    n = np.where(ok, np.searchsorted(sig.t, np.where(ok, thi, 0.0), side='right') - i0, 0)
    for m in np.unique(n[n >= 3]):
        rows = np.flatnonzero(n == m)
        for a in range(0, len(rows), _ROWS):
            r = rows[a:a + _ROWS]
            w = _Window(sig, i0[r][:, None] + np.arange(m))
            votes = np.empty((len(strategies), len(r)))
            for s, (name, op) in enumerate(strategies):
                x = w.get(name)
                votes[s] = sig.t[i0[r] + (x.argmax(axis=1) if op == 'MAX' else x.argmin(axis=1))]
                votes[s, x.std(axis=1) < 1e-10] = np.nan
            out[r] = _median(votes)
    return out


def annotate_beats_batch(df: pd.DataFrame, r_peak_times: np.ndarray, r_turn_times: np.ndarray) -> dict:
    """Wie `annotate_beat_hierarchical`, für alle Schläge gemeinsam: Marker-Name → Array der Zeitpunkte. Zeitachse muss aufsteigend sein."""
    sig = Signals(df)
    r_peak = np.asarray(r_peak_times, float)
    res = {'R_peak': r_peak, 'R_turn': np.array(r_turn_times, float)}

    def find(marker, rows=slice(None)):
        w = HIERARCHICAL_WINDOWS[marker]
        return consensus_batch(sig, res[w['anchor']][rows], w['lo_ms'], w['hi_ms'], HIERARCHICAL_STRATEGIES[marker])

    missing = np.isnan(res['R_turn'])
    if missing.any():
        res['R_turn'][missing] = find('R_turn', missing)
    for marker in ('S_on', 'S_off', 'Q_on', 'P_peak', 'P_on', 'P_off', 'T_on', 'T_turn1', 'T_turn2', 'T_off'):
        res[marker] = find(marker)
    res['Q_off'] = r_peak + Q_OFF_OFFSET_S
    return res
