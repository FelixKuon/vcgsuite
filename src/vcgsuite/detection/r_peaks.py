import numpy as np
import pandas as pd
from scipy.signal import find_peaks, peak_prominences

from .._core import core
from .._timeaxis import median_dt, samples

# Mindestabstand zweier R-Zacken nach dem örtlichen Takt: RR_FRACTION x RR, begrenzt auf [MIN_RR_FAST_MS, MIN_RR_MS]
MIN_RR_MS = 400.0        # gilt bis rund 97/min (RR >= 615 ms); hält die T-Spitze (bei langsamem Puls 300-370 ms nach R) heraus
MIN_RR_FAST_MS = 200.0   # Untergrenze: 300/min
RR_FRACTION = 0.65
RR_BEATS = 9             # Takt = Median über so viele Zacken
SAME_HEIGHT = 0.75       # niedriger als dieser Anteil einer Zacke in der Nähe (T-Welle, Kerbe): zählt nicht für den Takt


def _thin_out(pos: np.ndarray, height: np.ndarray, dist: np.ndarray, near: int = 0, ratio: float = 0.0) -> np.ndarray:
    """Maske der Zacken, die übrig bleiben: die höchste zuerst, sie verdrängt Nachbarn näher als `dist` (wie `find_peaks(distance=...)`, aber mit
    einem Abstand je Zacke; zwischen zweien gilt der kleinere, sonst fehlt der erste und letzte Schlag einer schnellen Episode) und Nachbarn
    näher als `near`, die niedriger sind als `ratio` x ihre Höhe."""
    p, h, d, n = pos.tolist(), height.tolist(), dist.tolist(), len(pos)
    keep = [True] * n
    for j in np.argsort(height)[::-1].tolist():                              # Reihenfolge bei gleicher Höhe wie in scipy
        if not keep[j]:
            continue
        for step in (-1, 1):
            k = j + step
            while 0 <= k < n and (gap := abs(p[k] - p[j])) < max(d[j], near):
                if gap < min(d[j], d[k]) or (gap < near and h[k] < ratio * h[j]):
                    keep[k] = False
                k += step
    return np.array(keep, dtype=bool)


def _local_min_distance(sig: np.ndarray, cand: np.ndarray, local_prom: np.ndarray, dt: float) -> np.ndarray:
    """Mindestabstand [Abtastpunkte] an jeder Kandidatenzacke `cand`, aus dem Takt der Umgebung.

    Takt: ungefähr gleich hohe Zacken mit mindestens `MIN_RR_FAST_MS` Abstand, davon je Zacke der größere der beiden Nachbarabstände, gleitender
    Median. Zählt eine T-Welle hier doch mit, wechseln kurze und lange Abstände; der größere bleibt dann nahe am wahren RR."""
    n_max, n_fast = (max(1, samples(ms, dt, truncate=True)) for ms in (MIN_RR_MS, MIN_RR_FAST_MS))
    beat = cand[_thin_out(cand, sig[cand], np.full(len(cand), n_fast), near=n_max, ratio=SAME_HEIGHT)]
    beat = beat[peak_prominences(sig, beat)[0] >= local_prom[beat]]
    if len(beat) < 3:
        return np.full(len(cand), n_max)
    rr = np.diff(beat) * dt * 1000.0
    rr = pd.Series(np.maximum(np.r_[rr[0], rr], np.r_[rr, rr[-1]])).rolling(RR_BEATS, center=True, min_periods=1).median().to_numpy()
    min_rr = np.clip(RR_FRACTION * np.interp(cand, beat, rr), MIN_RR_FAST_MS, MIN_RR_MS)
    return np.array([max(1, samples(ms, dt, truncate=True)) for ms in min_rr.tolist()])


def detect_r_peaks(df: pd.DataFrame, percentile: float = 95, prom_frac: float = 0.30,
                    min_rr_ms: float | None = None, window_s: float = 10.0
                    ) -> tuple[np.ndarray, np.ndarray]:
    """
    Detektiert R_peak+ im A_abs-Signal mit adaptiver, fensterbasierter Schwelle.

    Parameters
    ----------
    min_rr_ms : float | None
        Mindestabstand zweier R-Zacken. None (Standard): nach dem örtlichen Takt, 65 % des RR-Abstands, höchstens 400 ms (bis rund
        97/min) und mindestens 200 ms (300/min). Eine Zahl gilt fest für die ganze Aufnahme; 400.0 rechnet wie bis 0.5.0 und verliert
        über 150/min meist jeden zweiten Schlag.
    window_s : float
        Breite des gleitenden Fensters in Sekunden für lokale Normierung.
        Typisch: 5–15 s. Kleiner = reaktiver, größer = stabiler.

    Returns
    -------
    r_peak_times  : np.ndarray  –  Zeitpunkte [s]
    r_peak_values : np.ndarray  –  Amplitudenwerte
    """
    t   = df['Time'].values
    sig = df['A_abs'].values.astype(float)
    dt  = median_dt(t)
    fs  = 1.0 / dt

    win_samples = max(1, samples(window_s * 1000.0, dt, truncate=True))

    # ── Lokale Statistiken per gleitendem Fenster ─────────────────────────
    # Echtes lokales Perzentil via pandas rolling().quantile() (robust).
    # Hinweis Migration: Im Original (detect_r_peaks.py) wurde hier zuerst
    # eine schnellere, aber ungenutzte Approximation über uniform_filter1d
    # berechnet, deren Ergebnis sofort durch die untenstehende
    # rolling().quantile()-Variante überschrieben wurde, ohne je verwendet
    # zu werden. Dieser tote Code wurde entfernt.
    kernel = core() if np.isfinite(sig).all() else None                      # Rust-Kern: dasselbe Perzentil, schneller
    rolling = pd.Series(sig).rolling(win_samples, center=True, min_periods=win_samples // 2)
    local_height = (
        (rolling.quantile(percentile / 100.0) if kernel is None
         else pd.Series(kernel.rolling_quantile(sig, win_samples, percentile / 100.0)))
        .bfill().ffill()
        .values
    )
    local_prom = prom_frac * local_height

    # ── Peak-Detektion mit sample-genauen Schwellen ───────────────────────
    if min_rr_ms is None:                                                    # Reihenfolge wie in find_peaks: Höhe, Abstand, Prominenz
        cand, _ = find_peaks(sig, height=local_height)
        peaks = cand[_thin_out(cand, sig[cand], _local_min_distance(sig, cand, local_prom, dt))]
        peaks = peaks[peak_prominences(sig, peaks)[0] >= local_prom[peaks]]
    else:
        peaks, _ = find_peaks(
            sig,
            distance  = max(1, samples(min_rr_ms, dt, truncate=True)),
            height    = local_height,   # array → pro Sample adaptiv
            prominence= local_prom,     # array → pro Sample adaptiv
        )

    rr_ms = np.diff(t[peaks]) * 1000
    print(f"Sampling-Rate:     {fs:.1f} Hz")
    print(f"Fensterbreite:     {window_s:.1f} s  ({win_samples} Samples)")
    print(f"Detektierte Peaks: {len(peaks)}")
    print(f"Ø RR-Abstand:      {np.mean(rr_ms):.1f} ms")
    print(f"Ø HF:              {60 / (np.mean(rr_ms) / 1000):.1f} bpm")
    print(f"RR-Bereich:        {np.min(rr_ms):.0f} – {np.max(rr_ms):.0f} ms")

    return t[peaks], sig[peaks]
