# ══════════════════════════════════════════════════════════════════════════
#  ATEMFREQUENZ — Suchbereich nach Herzfrequenz, Kombination (CCA),
#                 Bestätigung und Prüfung gegen die Herzfrequenz
#
#  Übernommen aus der Desktop-App `ecg-breathing-app` (core/edr.py,
#  core/fusion.py, Stand 2026-12), damit die Verfahren ohne die App nutzbar
#  sind. Gleiche Rechenwege, gleiche Konstanten; die App prüft das mit einem
#  Vergleichstest. Begründungen, Belege und verworfene Alternativen:
#  docs/atemfrequenz.md.
#
#  Abhängigkeit: df_rr aus `vcgsuite.hrv.prep.build_rr_dataframe()`
#  (Spalten Time, RR_interval, RR_derived, Rpeak_r, Rpeak_ca); ein
#  Einkanal-EKG darf statt Rpeak_r/Rpeak_ca die Spalte QRS_amp haben.
#
#  Einstieg:    estimate_resp_rate()  → Atemfrequenz eines Fensters (RespRate)
#  Bausteine:   heart_rate_track(), hr_resp_band(), hr_band_weight(), hr_fits()
#               edr_series(), resp_scalogram(), window_ridge_rate()
#               cca_channels(), cca_resp_rate(), choose_resp_rate()
#               theta_wraps(), window_theta_wraps()
#
#  Zeiten in Sekunden, Frequenzen in Hz, Atem- und Herzfrequenz in 1/min.
# ══════════════════════════════════════════════════════════════════════════

"""Atemfrequenz aus EDR-Signalen: Suchbereich nach Herzfrequenz, Kombination mehrerer Signale (CCA), Bestätigung
durch einen zweiten, unabhängigen Schätzer und Prüfung gegen die Herzfrequenz.

**Suchbereich nach Herzfrequenz.** Die Atemfrequenz wird nur dort gesucht, wo sie zur Herzfrequenz passt: zwischen
HF/``PRQ_MAX`` und HF/``PRQ_MIN`` (2,5 bis 16 Schläge je Atemzug). Unten, weil bei hoher Herzfrequenz die stärkste
langsame Schwingung die Blutdruckwelle (~0,1 Hz, Mayer-Welle) ist und nicht die Atmung; oben, weil eine Schlagreihe
höchstens HF/2 abbilden kann (Nyquist). Weich gewichtet (Butterworth 2. Ordnung, ``hr_band_weight``), nicht hart
abgeschnitten: steilere Flanken verloren in der Simulation echte Grenzfälle.

**Kombination (CCA).** Je Kandidatenfrequenz f die kanonische Korrelation zwischen X = [RR, Amplitude, Rotation] (soweit
vorhanden) und Y = [sin 2πft, cos 2πft]. Wert ρ1²·(ρ2² + 0,3²): ein Signal darf tragen, ein Gipfel in nur einem Signal
(Blutdruckwelle im RR) gewinnt nicht; quadriert, damit ein drittes Signal das Grundrauschen nicht anhebt.

**Bestätigung.** Ridge (ein Signal, Wavelet) und Kombination sind unabhängig gerechnet; liegen sie höchstens
``AGREE_BPM`` auseinander, gilt die Atemfrequenz als bestätigt. Verwendet wird immer der gewählte Schätzer.

**Prüfung.** ``hr_fits``: passt die verwendete Atemfrequenz zur Herzfrequenz? Läuft immer, auch ohne Suchbereich und
bei fester Atemfrequenz.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pywt
from scipy.interpolate import interp1d
from scipy.signal import butter, detrend, savgol_filter, sosfiltfilt, sosfreqz

# ── Konstanten (wie in der App; Begründung in docs/atemfrequenz.md) ──────

FS_RESP = 4.0                 # Hz — Raster der Reihen (wie FS_INTERP)
PRQ_MIN = 2.5                 # Schläge je Atemzug, Untergrenze (Nyquist der Schlagreihe: 2, mit Abstand)
PRQ_MAX = 16.0                # Schläge je Atemzug, Obergrenze (HF > 100 und ~6/min passt nicht zusammen)
BAND_ORDER = 2                # Butterworth-Ordnung des Suchbereichs (weiche Flanken)
HR_TRACK_S = 60.0             # Herzfrequenz: gleitender Median der RR über dieses Fenster
CWT_FMAX_CAP = 1.0            # Hz — bis hierhin wird der Wavelet-Bereich bei hoher HF erweitert
WAVELET = "cmor2.5-1.5"       # wie hrv.analysis._compute_cwt

# Hochpass je Kanal vor dem Wavelet (Butterworth 1. Ordnung). RR_derived 0,05 Hz statt 0,15 Hz wie in
# hrv.analysis.EDR_CONFIG: 0,15 Hz filtert langsame Atmung (< 9/min) weg.
EDR_HIGHPASS_HZ = {"Rpeak_ca": 0.03, "Rpeak_r": 0.03, "QRS_amp": 0.03, "RR_derived": 0.05}
AMPLITUDE_CHANNELS = ("Rpeak_r", "QRS_amp")   # Rpeak_r = |R| des Herzvektors, QRS_amp = Einkanal-EKG

CCA_HP_HZ = 0.03              # Hochpass vor der CCA (Drift)
CCA_LEAD_S = 40.0             # Vorlauf für den Hochpass (Einschwingen außerhalb des Fensters)
CCA_STEP_BPM = 0.25           # Raster der Kandidatenfrequenzen [1/min]
CCA_RHO2_FLOOR = 0.3          # Wert = ρ1² · (ρ2² + FLOOR²)
CCA_MIN_S = 20.0              # kürzestes Fenster [s]
CCA_MIN_BEATS = 15
RR_JUMP = 0.2                 # RR-Sprünge (> 20 % vom gleitenden Median) auslassen
AGREE_BPM = 2.0               # Ridge und Kombination gelten als einig, wenn höchstens so weit auseinander [1/min]

RATE_SOURCES = ("cca", "ridge", "manual")


# ── Ergebnisse ────────────────────────────────────────────────────────────

@dataclass
class RespScalogram:
    t: np.ndarray                  # Zeit [s]
    freqs: np.ndarray              # Hz
    power: np.ndarray              # (n_freqs, n_t), ungewichtet
    ridge: np.ndarray              # Hz je Zeitpunkt, NaN am Rand (CWT-Randeffekt)
    band: Optional[tuple] = None   # (untere, obere Grenze) des Suchbereichs [Hz] je Zeitpunkt, None ohne


@dataclass
class CcaResult:
    rpm: float                     # Atemfrequenz [1/min] mit dem höchsten Wert
    rho1: float                    # kanonische Korrelationen dort (ρ1 >= ρ2)
    rho2: float
    grid: np.ndarray               # Kandidaten [1/min]
    score: np.ndarray              # Wert je Kandidat (mit Gewicht des Suchbereichs), auf 1 normiert
    channels: tuple                # Signale der Kombination
    window: tuple
    hr_bpm: Optional[float]


@dataclass
class RespRate:
    """Atemfrequenz eines Fensters und woher sie kommt."""
    source: str                    # gewählt: cca (Kombination) | ridge (ein Signal) | manual
    used: Optional[str]            # verwendet: cca | ridge | manual | None (cca ohne CCA im Fenster: ridge als Ersatz)
    rpm: Optional[float]
    ridge_rpm: Optional[float]
    cca: Optional[CcaResult]
    agree: Optional[bool]          # Ridge und Kombination höchstens AGREE_BPM auseinander (None: nicht beide da)
    hr_bpm: Optional[float] = None
    hr_ok: Optional[bool] = None   # passt zur Herzfrequenz (hr_fits); None ohne beide Werte
    channel: Optional[str] = None  # Signal des Ridge
    scalogram: Optional[RespScalogram] = None

    @property
    def cca_rpm(self) -> Optional[float]:
        return None if self.cca is None else self.cca.rpm

    @property
    def f_resp(self) -> Optional[float]:
        """Atemfrequenz in Hz (z. B. für ``compute_rsa_amplitude``)."""
        return None if self.rpm is None else self.rpm / 60.0

    @property
    def beats_per_breath(self) -> Optional[float]:
        if self.rpm is None or self.hr_bpm is None or self.rpm <= 0:
            return None
        return self.hr_bpm / self.rpm


# ── Suchbereich nach Herzfrequenz ─────────────────────────────────────────

def heart_rate_track(df_rr: pd.DataFrame, t: np.ndarray, win_s: float = HR_TRACK_S) -> Optional[np.ndarray]:
    """Herzfrequenz [1/min] auf dem Raster ``t``: 60 / Median der RR im gleitenden Fenster ``win_s`` (robust gegen
    einzelne Artefakte). None ohne RR."""
    if "RR_interval" not in df_rr.columns or not len(t):
        return None
    tb = df_rr["Time"].to_numpy(float)
    rr = df_rr["RR_interval"].to_numpy(float)
    ok = np.isfinite(tb) & np.isfinite(rr) & (rr > 0)
    tb, rr = tb[ok], rr[ok]
    if len(tb) < 5:
        return None
    grid = np.arange(t[0], t[-1] + 1.0, 1.0)
    lo = np.searchsorted(tb, grid - win_s / 2)
    hi = np.searchsorted(tb, grid + win_s / 2)
    med = np.array([np.median(rr[a:b]) if b - a >= 3 else np.nan for a, b in zip(lo, hi)])
    good = np.isfinite(med)
    if not good.any():
        return None
    hr = 60.0 / np.interp(grid, grid[good], med[good])
    return np.interp(t, grid, hr)


def hr_resp_band(hr_bpm, prq_min: float = PRQ_MIN, prq_max: float = PRQ_MAX) -> Tuple[np.ndarray, np.ndarray]:
    """Suchbereich [Hz] zur Herzfrequenz: (HF/prq_max, HF/prq_min). HF 120/min → 0,125–0,8 Hz (7,5–48/min)."""
    hr = np.asarray(hr_bpm, float)
    return hr / prq_max / 60.0, hr / prq_min / 60.0


def hr_band_weight(freqs: np.ndarray, hr_bpm, fs: float = FS_RESP, prq_min: float = PRQ_MIN,
                   prq_max: float = PRQ_MAX, order: int = BAND_ORDER) -> np.ndarray:
    """Gewicht je (Frequenz, Zeitpunkt): |H(f)|⁴ eines Butterworth-Bandpasses ``order`` mit den Grenzen
    ``hr_resp_band`` — wie ein vorwärts-rückwärts angewandter Filter auf die Leistung. HF auf 0,5/min gerundet
    (Zwischenspeicher je Wert). ``hr_bpm`` Zahl oder Reihe; Ergebnis (len(freqs), len(hr_bpm))."""
    nyq = fs / 2
    keys = np.round(np.atleast_1d(np.asarray(hr_bpm, float)) * 2) / 2
    W = np.empty((len(freqs), len(keys)))
    for key in np.unique(keys):
        lo, hi = hr_resp_band(key, prq_min, prq_max)
        hi = min(float(hi), 0.95 * nyq)
        lo = min(float(lo), 0.5 * hi)
        sos = butter(order, [lo / nyq, hi / nyq], btype="band", output="sos")
        _, h = sosfreqz(sos, worN=freqs, fs=fs)
        W[:, keys == key] = (np.abs(h) ** 4)[:, None]
    return W


def hr_fits(rpm: Optional[float], hr_bpm: Optional[float], prq_min: float = PRQ_MIN,
            prq_max: float = PRQ_MAX) -> Optional[bool]:
    """Passt die Atemfrequenz zur Herzfrequenz: HF/prq_max <= rpm <= HF/prq_min (2,5 bis 16 Schläge je Atemzug)?
    None, wenn einer der Werte fehlt."""
    if rpm is None or hr_bpm is None or not np.isfinite(hr_bpm) or rpm <= 0:
        return None
    return bool(hr_bpm / prq_max - 1e-9 <= rpm <= hr_bpm / prq_min + 1e-9)


# ── EDR-Reihe und Wavelet mit Suchbereich ─────────────────────────────────

def edr_series(df_rr: pd.DataFrame, channel: str, fs: float = FS_RESP, f_hp: Optional[float] = None,
               order: int = 1) -> Tuple[np.ndarray, np.ndarray]:
    """Beat-Reihe ``channel`` kubisch auf das Raster ``fs``, Butterworth-Hochpass ``f_hp`` (Voreinstellung je Kanal
    ``EDR_HIGHPASS_HZ``; 0 = nur Mittelwert abziehen), vorwärts-rückwärts. -> (t, Signal)."""
    if channel not in df_rr.columns:
        raise ValueError(f"Kanal {channel!r} fehlt in df_rr.")
    t_raw = df_rr["Time"].to_numpy(float)
    y_raw = df_rr[channel].to_numpy(float)
    ok = np.isfinite(t_raw) & np.isfinite(y_raw)
    t_raw, y_raw = t_raw[ok], y_raw[ok]
    keep = np.concatenate([[True], np.diff(t_raw) > 0])          # doppelte/rückwärts laufende Zeiten raus
    t_raw, y_raw = t_raw[keep], y_raw[keep]
    if len(t_raw) < 15:
        raise ValueError(f"Zu wenige Beats für ein EDR-Signal ({len(t_raw)}, mindestens 15).")
    t = np.arange(t_raw[0], t_raw[-1], 1.0 / fs)
    raw = interp1d(t_raw, y_raw, kind="cubic")(t)
    f_hp = EDR_HIGHPASS_HZ.get(channel, 0.03) if f_hp is None else f_hp
    if not f_hp:
        return t, raw - raw.mean()
    sos = butter(order, f_hp / (fs / 2), btype="high", output="sos")
    if len(raw) <= 3 * (2 * len(sos) + 1) * 2:
        raise ValueError("Aufnahme zu kurz für den EDR-Hochpass.")
    return t, sosfiltfilt(sos, raw)


def resp_scalogram(t: np.ndarray, signal: np.ndarray, hr_bpm: Optional[np.ndarray] = None, fs: float = FS_RESP,
                   cwt_fmin: float = 0.01, cwt_fmax: float = 0.5, nscales: int = 150, ridge_fmin: float = 0.05,
                   ridge_fmax: float = 0.5, edge_s: float = 20.0, prq_min: float = PRQ_MIN,
                   prq_max: float = PRQ_MAX) -> RespScalogram:
    """Morlet-CWT (wie ``hrv.analysis._compute_cwt``) und Ridge = Frequenz der größten Leistung je Zeitpunkt
    (Savitzky-Golay, 51 Punkte, Grad 1), gesucht zwischen ``ridge_fmin`` und ``ridge_fmax``; die ersten und letzten
    ``edge_s`` Sekunden sind verworfen (Randeffekt).

    Mit ``hr_bpm`` (Herzfrequenz [1/min] je Zeitpunkt, z. B. ``heart_rate_track``) sucht der Ridge in der mit dem
    Suchbereich gewichteten Leistung (``hr_band_weight``); ``power`` bleibt ungewichtet, damit das Bild auch die
    gedämpfte Blutdruckwelle zeigt. Reicht der Suchbereich über ``cwt_fmax`` hinaus (ab HF ~75/min), wird der
    Wavelet-Bereich bis HF/prq_min erweitert (höchstens ``CWT_FMAX_CAP``)."""
    adaptive = hr_bpm is not None and np.isfinite(hr_bpm).any()
    fmax, rmax = cwt_fmax, ridge_fmax
    if adaptive:
        need = float(np.nanmax(hr_resp_band(hr_bpm, prq_min, prq_max)[1]))
        if need > fmax:
            fmax = max(fmax, min(CWT_FMAX_CAP, 0.95 * fs / 2, need * 1.1))
            rmax = max(rmax, min(fmax, need))
    freqs = np.linspace(cwt_fmin, fmax, nscales)
    scales = pywt.central_frequency(WAVELET) * fs / freqs
    coeffs, _ = pywt.cwt(signal - signal.mean(), scales, WAVELET, sampling_period=1.0 / fs)
    power = np.abs(coeffs) ** 2
    seen, band = power, None
    if adaptive:
        seen = power * hr_band_weight(freqs, hr_bpm, fs, prq_min, prq_max)
        band = hr_resp_band(hr_bpm, prq_min, prq_max)
    sel = (freqs >= ridge_fmin) & (freqs <= rmax)
    ridge = freqs[sel][seen[sel].argmax(axis=0)]
    wl = min(51, len(ridge) - (1 - len(ridge) % 2))
    if wl >= 5:
        ridge = savgol_filter(ridge, window_length=wl, polyorder=1)
    edge = int(edge_s * fs)
    if edge > 0:
        ridge = ridge.copy()
        ridge[:edge] = np.nan
        ridge[-edge:] = np.nan
    return RespScalogram(t=t, freqs=freqs, power=power, ridge=ridge, band=band)


def window_ridge_rate(scalo: RespScalogram, t0: float, t1: float) -> Optional[float]:
    """Median des Ridge im Fenster [Hz], None ohne gültigen Ridge."""
    m = (scalo.t >= t0) & (scalo.t <= t1)
    r = scalo.ridge[m]
    return float(np.nanmedian(r)) if m.any() and np.isfinite(r).any() else None


# ── Rotation: θ-Sprung bei ±180° ──────────────────────────────────────────

def theta_wraps(theta: np.ndarray) -> bool:
    """True, wenn ``θ`` (rad, zeitlich geordnet) zwischen zwei Schlägen um mehr als 180° springt, also ±180° kreuzt.
    Dann faltet sich ``Rpeak_ca`` = |φ + iθ| und schwingt mit der doppelten Atemfrequenz."""
    th = np.asarray(theta, float)
    th = th[np.isfinite(th)]
    return bool(len(th) > 1 and np.any(np.abs(np.diff(th)) > np.pi))


def window_theta_wraps(df_annotations: pd.DataFrame, df_analysis: pd.DataFrame, window: tuple) -> bool:
    """Springt θ des R-Vektors im Fenster bei ±180°? ``df_annotations`` mit ``t_R_peak+``, ``df_analysis`` mit
    ``Time``, ``X``, ``Y``, ``Z`` (wie für ``compute_beat_rotation``). False ohne Herzvektor."""
    if df_annotations is None or "t_R_peak+" not in df_annotations or df_analysis is None:
        return False
    if not {"Time", "X", "Y", "Z"} <= set(df_analysis.columns):
        return False
    tr = np.sort(df_annotations["t_R_peak+"].to_numpy(float))
    tr = tr[np.isfinite(tr) & (tr >= float(window[0])) & (tr <= float(window[1]))]
    if len(tr) < 2:
        return False
    t = df_analysis["Time"].to_numpy(float)
    i = np.clip(np.searchsorted(t, tr, side="left"), 1, len(t) - 1)
    idx = np.where(np.abs(t[i - 1] - tr) <= np.abs(t[i] - tr), i - 1, i)       # nächster Abtastwert
    theta = np.arctan2(df_analysis["Y"].to_numpy(float)[idx], df_analysis["X"].to_numpy(float)[idx])
    return theta_wraps(theta)


# ── Kombination (CCA) ─────────────────────────────────────────────────────

def _cancorr(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    qx, _ = np.linalg.qr(X - X.mean(0))
    qy, _ = np.linalg.qr(Y - Y.mean(0))
    return np.linalg.svd(qx.T @ qy, compute_uv=False)


def _z(x: np.ndarray) -> np.ndarray:
    x = detrend(x)
    return (x - x.mean()) / (x.std() + 1e-12)


def amplitude_channel(columns) -> Optional[str]:
    """Erster vorhandener Amplitudenkanal (``Rpeak_r``, sonst ``QRS_amp``) oder None."""
    cols = set(columns)
    return next((c for c in AMPLITUDE_CHANNELS if c in cols), None)


def cca_channels(columns, rotation: bool = True) -> tuple:
    """Signale der Kombination, soweit vorhanden: RR, Amplitude (``Rpeak_r``, Einkanal ``QRS_amp``) und mit
    Herzvektor die Rotation ``Rpeak_ca`` (``rotation=False``, wenn θ im Fenster bei ±180° springt). Leer, wenn RR
    oder ein Amplitudenkanal fehlt."""
    cols = set(columns)
    amp = amplitude_channel(cols)
    if "RR_interval" not in cols or amp is None:
        return ()
    return ("RR_interval", amp) + (("Rpeak_ca",) if rotation and "Rpeak_ca" in cols else ())


def fusion_series(df_rr: pd.DataFrame, window: tuple, channels: Sequence[str], fs: float = FS_RESP):
    """(t, Matrix [Zeit x Signal]) gleichmäßig im Fenster, hochpassgefiltert (``CCA_HP_HZ``, mit ``CCA_LEAD_S``
    Vorlauf); None, wenn zu wenig da ist. ``channels`` beginnt mit ``RR_interval`` (RR-Sprünge werden ausgelassen)."""
    t0, t1 = window
    channels = list(channels)
    ok = np.ones(len(df_rr), bool)
    for c in channels:
        ok &= np.isfinite(df_rr[c].to_numpy(float))
    d = df_rr[ok]
    rr_b = d["RR_interval"].to_numpy(float)
    med = pd.Series(rr_b).rolling(11, center=True, min_periods=3).median().to_numpy()
    d = d[np.abs(rr_b - med) <= RR_JUMP * med]
    tb = d["Time"].to_numpy(float)
    keep = np.r_[True, np.diff(tb) > 0]
    d, tb = d[keep], tb[keep]
    if len(tb) < 4 or ((tb >= t0) & (tb <= t1)).sum() < CCA_MIN_BEATS:
        return None
    a, b = max(tb[0], t0 - CCA_LEAD_S), min(tb[-1], t1 + CCA_LEAD_S)
    t = np.arange(a, b, 1.0 / fs)
    if len(t) < 16:
        return None
    X = np.column_stack([interp1d(tb, d[c].to_numpy(float), kind="cubic")(t) for c in channels])
    sos = butter(2, CCA_HP_HZ / (fs / 2), btype="high", output="sos")
    if len(t) > 3 * (2 * len(sos) + 1):
        X = sosfiltfilt(sos, X, axis=0)
    m = (t >= t0) & (t <= t1)
    return t[m], X[m]


def cca_grid(hr_bpm: Optional[float], ridge_fmin: float = 0.05, ridge_fmax: float = 0.5, hr_adaptive: bool = True,
             prq_min: float = PRQ_MIN, fs: float = FS_RESP) -> np.ndarray:
    """Kandidatenfrequenzen [1/min]: wie der Ridge (ridge_fmin..ridge_fmax), mit Suchbereich nach HF bis HF/prq_min."""
    lo, hi = ridge_fmin * 60, ridge_fmax * 60
    if hr_adaptive and hr_bpm is not None and np.isfinite(hr_bpm):
        hi = max(hi, min(0.95 * fs / 2 * 60, hr_bpm / prq_min))
    return np.arange(lo, hi + 1e-9, CCA_STEP_BPM)


def cca_resp_rate(df_rr: pd.DataFrame, window: tuple, hr_bpm: Optional[float] = None,
                  channels: Optional[Sequence[str]] = None, rotation: bool = True, hr_adaptive: bool = True,
                  ridge_fmin: float = 0.05, ridge_fmax: float = 0.5, prq_min: float = PRQ_MIN,
                  prq_max: float = PRQ_MAX, fs: float = FS_RESP) -> Optional[CcaResult]:
    """Atemfrequenz im Fenster aus RR, Amplitude und (wenn vorhanden) Rotation gemeinsam: kanonische Korrelation mit
    [sin, cos] je Kandidatenfrequenz, Wert ρ1²·(ρ2² + ``CCA_RHO2_FLOOR``²), mit ``hr_adaptive`` und ``hr_bpm``
    gewichtet mit dem Suchbereich. ``channels`` von Hand (beginnend mit ``RR_interval``), sonst ``cca_channels``.
    None ohne RR und Amplitude oder bei zu kurzem Fenster (< ``CCA_MIN_S``)."""
    chans = tuple(channels) if channels is not None else cca_channels(df_rr.columns, rotation)
    t0, t1 = window
    if len(chans) < 2 or chans[0] != "RR_interval" or not set(chans) <= set(df_rr.columns) or t1 - t0 < CCA_MIN_S:
        return None
    s = fusion_series(df_rr, window, chans, fs)
    if s is None:
        return None
    t, M = s
    X = np.column_stack([_z(M[:, j]) for j in range(M.shape[1])])
    grid = cca_grid(hr_bpm, ridge_fmin, ridge_fmax, hr_adaptive, prq_min, fs)
    rho = np.zeros((len(grid), 2))
    for i, f in enumerate(grid / 60.0):
        w = 2 * np.pi * f * t
        r = _cancorr(X, np.column_stack([np.sin(w), np.cos(w)]))
        rho[i, :len(r)] = r[:2]
    score = rho[:, 0] ** 2 * (rho[:, 1] ** 2 + CCA_RHO2_FLOOR ** 2)    # erklärte Varianz, wie Leistung beim Ridge
    if hr_adaptive and hr_bpm is not None and np.isfinite(hr_bpm):
        score = score * hr_band_weight(grid / 60.0, hr_bpm, fs, prq_min, prq_max)[:, 0]
    if not np.isfinite(score).any() or np.nanmax(score) <= 0:
        return None
    k = int(np.nanargmax(score))
    return CcaResult(rpm=float(grid[k]), rho1=float(rho[k, 0]), rho2=float(rho[k, 1]), grid=grid,
                     score=score / score[k], channels=chans, window=(t0, t1), hr_bpm=hr_bpm)


# ── Wahl, Bestätigung, Prüfung ────────────────────────────────────────────

def choose_resp_rate(source: str, ridge_rpm: Optional[float], cca: Optional[CcaResult],
                     manual_rpm: Optional[float] = None, hr_bpm: Optional[float] = None,
                     prq_min: float = PRQ_MIN, prq_max: float = PRQ_MAX) -> RespRate:
    """Atemfrequenz nach Quelle: ``cca`` (Kombination; ohne CCA im Fenster der Ridge), ``ridge`` (ein Signal),
    ``manual`` (``manual_rpm``). ``agree``: Ridge und Kombination höchstens ``AGREE_BPM`` auseinander (Bestätigung
    durch den anderen Schätzer). Mit ``hr_bpm`` die Prüfung ``hr_fits``."""
    if source not in RATE_SOURCES:
        raise ValueError(f"source muss eines von {RATE_SOURCES} sein, nicht {source!r}")
    cca_rpm = None if cca is None else cca.rpm
    agree = None if ridge_rpm is None or cca_rpm is None else abs(ridge_rpm - cca_rpm) <= AGREE_BPM
    if source == "manual":
        used, rpm = ("manual", float(manual_rpm)) if manual_rpm else (None, None)
    elif source == "ridge":
        used, rpm = ("ridge", ridge_rpm) if ridge_rpm is not None else (None, None)
    elif cca_rpm is not None:
        used, rpm = "cca", cca_rpm
    elif ridge_rpm is not None:
        used, rpm = "ridge", ridge_rpm
    else:
        used, rpm = None, None
    return RespRate(source=source, used=used, rpm=rpm, ridge_rpm=ridge_rpm, cca=cca, agree=agree, hr_bpm=hr_bpm,
                    hr_ok=hr_fits(rpm, hr_bpm, prq_min, prq_max))


def estimate_resp_rate(df_rr: pd.DataFrame, window: Optional[tuple] = None, source: str = "cca",
                       channel: Optional[str] = None, hr_adaptive: bool = True, manual_rpm: Optional[float] = None,
                       rotation: bool = True, f_hp: Optional[float] = None, fs: float = FS_RESP,
                       prq_min: float = PRQ_MIN, prq_max: float = PRQ_MAX) -> RespRate:
    """Atemfrequenz eines Fensters in einem Aufruf (wie die App im Bereich Atmung).

    - ``window``: (t0, t1) in s; None = ganze Aufnahme.
    - ``source``: ``"cca"`` Kombination (Standard), ``"ridge"`` ein Signal (``channel``), ``"manual"``.
    - ``channel``: Signal des Ridge (Voreinstellung: Amplitude, sonst ``RR_derived``). Bei der Kombination bestätigt
      sein Ridge, bei ``"ridge"`` ist er die Atemfrequenz und die Kombination bestätigt.
    - ``hr_adaptive``: Suchbereich nach Herzfrequenz (Standard an). Die Prüfung ``hr_fits`` läuft immer.
    - ``rotation``: Rotation in der Kombination; mit Herzvektor ``not window_theta_wraps(...)`` übergeben.

    Ergebnis ``RespRate`` mit ``rpm``, ``used``, ``ridge_rpm``, ``cca_rpm``, ``agree``, ``hr_bpm``, ``hr_ok``,
    ``beats_per_breath`` und dem Scalogramm des Ridge-Signals."""
    if source not in RATE_SOURCES:
        raise ValueError(f"source muss eines von {RATE_SOURCES} sein, nicht {source!r}")
    channel = channel or amplitude_channel(df_rr.columns) or "RR_derived"
    t, sig = edr_series(df_rr, channel, fs, f_hp)
    hr_track = heart_rate_track(df_rr, t)
    if window is None:
        window = (float(t[0]), float(t[-1]))
    t0, t1 = window
    hr = None
    if hr_track is not None:
        m = (t >= t0) & (t <= t1) & np.isfinite(hr_track)
        hr = float(np.median(hr_track[m])) if m.any() else None
    scalo = resp_scalogram(t, sig, hr_track if hr_adaptive else None, fs, prq_min=prq_min, prq_max=prq_max)
    f_ridge = window_ridge_rate(scalo, t0, t1)
    cca = cca_resp_rate(df_rr, (t0, t1), hr, rotation=rotation, hr_adaptive=hr_adaptive, prq_min=prq_min,
                        prq_max=prq_max, fs=fs)
    out = choose_resp_rate(source, None if f_ridge is None else f_ridge * 60, cca, manual_rpm, hr, prq_min, prq_max)
    out.channel, out.scalogram = channel, scalo
    return out
