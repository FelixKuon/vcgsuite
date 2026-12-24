"""Alle schlagweisen Schleifenmerkmale in einer Tabelle, wahlweise mit dem Rust-Kern `vcgcore`.

`loop_table` liefert die Spalten von `merge_loop_features` (P, QRS, T, Meta) sowie `QT_ms`, `VM_*` und `VD_*`. Ist das optionale
Paket `vcgcore` installiert (Quelltext: `rust/`), rechnet es alle Schläge in einem Aufruf (rund 50-mal schneller), sonst die
Python-Funktionen. Die Python-Funktionen sind die Referenz; die Werte beider Wege sind gleich bis auf Rundung (`tests/test_table.py`).
"""

from __future__ import annotations

import contextlib
import io

import numpy as np
import pandas as pd

from ..._core import core
from ..._timeaxis import ascending, median_dt, nearest_index
from ._shared import resolve_fs
from .baseline import _column, baseline_d_windows, previous_t_off
from .merge import META_COLS, P_COLS, QRS_COLS, T_COLS, merge_loop_features
from .p_wave import compute_p_wave_features
from .qrs_complex import compute_qrs_features
from .t_wave import build_vagus_features, compute_t_wave_features
from .vcg_dir import compute_vcg_dir_features
from .vcg_morph import compute_vcg_morph_features

MARKS = ("t_P_on", "t_P_peak", "t_P_off", "t_Q_on", "t_Q_off", "t_S_off", "t_T_on", "t_T_turn1", "t_T_off", "t_R_peak+")


def _axes(t: np.ndarray, V: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """`loop_svd(V[idx(a):idx(b) + 1])[1][0]` je Schlag (NaN unter 4 Punkten): gleich lange Schleifen in einem LAPACK-Aufruf.

    Das Vorzeichen einer SVD-Achse ist willkürlich; `theta_P_QRS`, `theta_P_T`, `theta_QRS_P` und `theta_QRS_T_svd` hängen daran.
    Damit beide Wege dieselben Winkel liefern, übernimmt der Kern das Vorzeichen von hier."""
    out = np.full((len(a), 3), np.nan)
    ok = np.isfinite(a) & np.isfinite(b)
    i = np.array([nearest_index(x, t) if k else 0 for x, k in zip(a, ok)], int)
    n = np.array([nearest_index(x, t) + 1 if k else 0 for x, k in zip(b, ok)], int) - i
    for m in np.unique(n[n >= 4]):
        rows = np.flatnonzero(n == m)
        seg = V[i[rows][:, None] + np.arange(m)]
        out[rows] = np.linalg.svd(seg - seg.mean(axis=1, keepdims=True), full_matrices=False)[2][:, 0]
    return out


def _with_core(kernel, df: pd.DataFrame, ann: pd.DataFrame, df_r: pd.DataFrame) -> pd.DataFrame:
    t, V = df["Time"].to_numpy(float), df[["X", "Y", "Z"]].to_numpy(float)
    m = {c: _column(ann, c) for c in MARKS}
    end = np.where(np.isfinite(m["t_S_off"]), m["t_S_off"], m["t_Q_off"])
    windows = baseline_d_windows(df, m["t_Q_on"], previous_t_off(ann))
    base = np.array([(np.nan,) * 3 if w is None else w for w in windows], float).reshape(-1, 3)
    axes = np.hstack([_axes(t, V, m["t_P_on"], m["t_P_off"]), _axes(t, V, m["t_Q_on"], end), _axes(t, V, m["t_T_on"], m["t_T_off"])])
    names, values = kernel.loop_table(t, V, np.column_stack([m[c] for c in MARKS]), base, axes, median_dt(t), resolve_fs(df))
    out = pd.DataFrame(values, columns=names)
    out.insert(0, "beat_id", ann["beat_id"].to_numpy(int))
    r = df_r.drop_duplicates("beat_id").set_index("beat_id").reindex(out["beat_id"])
    out["RR_ms"], out["t_R_peak"] = r["RR_ms"].to_numpy(), m["t_R_peak+"]
    out["Rpeak_ca"], out["Rpeak_r"] = r["Rpeak_ca"].to_numpy(), r["Rpeak_r"].to_numpy()
    out["resp_phase"] = _column(ann, "resp_phase_x")
    rr = np.diff(m["t_R_peak+"], prepend=np.nan) * 1000
    out["QTc_Bazett"] = _column(out, "QT_ms") / np.sqrt(rr / 1000.0 + 1e-6)
    return out


def _with_python(df: pd.DataFrame, ann: pd.DataFrame, df_r: pd.DataFrame) -> pd.DataFrame:
    with contextlib.redirect_stdout(io.StringIO()):                          # die Einzelfunktionen drucken Zusammenfassungen
        p = compute_p_wave_features(df, ann, df_r)
        vagus = build_vagus_features(df, ann)
        out = merge_loop_features(p, compute_qrs_features(df, ann, vagus, p, df_r),
                                  compute_t_wave_features(df, ann, df_r, p, df_vagus=vagus), df_r)
    out["QT_ms"] = out["beat_id"].map(vagus.drop_duplicates("beat_id").set_index("beat_id").get("QT_ms", pd.Series(dtype=float)))
    extra = [f(df, ann).drop(columns="beat_id") for f in (compute_vcg_morph_features, compute_vcg_dir_features)]
    return pd.concat([out, *extra], axis=1)


def loop_table(df_analysis: pd.DataFrame, df_annotations: pd.DataFrame, df_r: pd.DataFrame, engine: str = "auto") -> pd.DataFrame:
    """Eine Zeile je Schlag (nach `beat_id`) mit allen P-, QRS-, T-, `VM_*`- und `VD_*`-Merkmalen.

    `df_analysis`: wie für die Einzelfunktionen, für die Geometrie also `geometry_frame(df)`. `engine`: "auto" (Kern, falls installiert
    und Zeitachse aufsteigend), "rust" oder "python"."""
    if engine not in ("auto", "rust", "python"):
        raise ValueError(f"engine={engine!r}: 'auto', 'rust' oder 'python'")
    ann = df_annotations.sort_values("beat_id").reset_index(drop=True)
    kernel = core() if engine != "python" else None
    if engine == "rust" and kernel is None:
        raise ImportError("Der Rust-Kern ist nicht installiert: pip install ./rust")
    if kernel is not None and (engine == "rust" or ascending(df_analysis["Time"].to_numpy())):
        out = _with_core(kernel, df_analysis, ann, df_r)
    else:
        out = _with_python(df_analysis, ann, df_r)
    head = list(dict.fromkeys([*P_COLS, *QRS_COLS, *T_COLS, *META_COLS, "QT_ms"]))
    cols = head + sorted(c for c in out.columns if c.startswith(("VM_", "VD_")))
    return out.reindex(columns=cols)                                          # gleiche Spalten auf beiden Wegen
