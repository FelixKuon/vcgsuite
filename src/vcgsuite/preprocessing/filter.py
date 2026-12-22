# ============================================================
#  SIGNALFILTERUNG
#  Pipeline:  1. ZapLine  (50 Hz + alle Harmonischen bis Nyquist)
#             2. FIR Hochpass  (Baseline Wander)
#             3. FIR Tiefpass  (Hochfrequentes Rauschen)
# ============================================================

from __future__ import annotations

import logging

import numpy as np
from scipy.signal import firwin, lfilter, oaconvolve

from ..config import FS

# Meldungen über `logging` statt `print` (seit 0.3.0): kein Text auf stdout, sichtbar mit
# `logging.basicConfig(level=logging.INFO)`.
_log = logging.getLogger(__name__)

# ── Filterparameter  (zentral anpassbar)
FLINE        = 50.0   # Netzfrequenz in Hz
NREMOVE_ZAP  = 1      # DSS-Komponenten für ZapLine
HP_CUTOFF    = 0.5    # Hochpass-Grenzfrequenz in Hz (bis vcgsuite 0.1: 1.5 Hz mit 201 Taps)
HP_KERNEL_S  = 4.0    # Länge des Hochpass-Kerns in s -> Taps skalieren mit der Abtastrate (1001 Taps bei 250 Hz,
                      # 2001 bei 500 Hz). Der frühere feste Wert 201 war bei 500 Hz ein Hochpass um ~5 Hz.
HP_TAPS      = None   # None = aus HP_KERNEL_S und fs; eine Zahl überschreibt (Legacy: hp_cutoff=1.5, hp_taps=201)
LP_CUTOFF    = 37.5   # Tiefpass-Grenzfrequenz in Hz
LP_TAPS      = 21     # FIR-Taps Tiefpass


def zapline(signals: list, fs: int = FS,
            fline: float = FLINE,
            nremove: int = NREMOVE_ZAP) -> list:
    """
    DSS ZapLine: entfernt Netzfrequenz und alle Harmonischen bis Nyquist.

    Parameters
    ----------
    signals : list of np.ndarray
        Liste von 1D-Signalarrays, beliebige Kanalanzahl.

    Returns
    -------
    list of np.ndarray, gleiche Reihenfolge wie Eingabe.

    Braucht `meegkit` (optional seit 0.3.0: ``pip install "vcgsuite[zapline]"``). Es wird erst hier importiert, weil es
    beim Import scikit-learn, pyriemann und matplotlib.pyplot nachlädt (mehrere Sekunden).
    """
    try:
        from meegkit import dss
    except ImportError as e:
        raise ImportError(
            "ZapLine braucht das Paket meegkit: pip install \"vcgsuite[zapline]\". "
            "Ohne ZapLine rechnen: use_zapline=False (filter_pipeline, filter_pipeline_dual, load_and_process)."
        ) from e
    raw = np.column_stack(signals)
    clean, _ = dss.dss_line(
        raw,
        fline=fline,
        sfreq=fs,
        nremove=nremove,
        nfft=4 * fs,
        nkeep=None,
        show=False,
    )
    n_harm = fs / 2 // fline
    _log.info("ZapLine: %s Hz, bis %.0f. Harmonische, nremove=%s", fline, n_harm, nremove)
    return [clean[:, i] for i in range(clean.shape[1])]


def hp_taps_for(fs: float, kernel_s: float = HP_KERNEL_S) -> int:
    """Ungerade Tap-Zahl für einen Hochpass-Kern von `kernel_s` Sekunden bei Abtastrate `fs`."""
    n = int(round(kernel_s * fs))
    return n + 1 if n % 2 == 0 else n


def _fir_filtfilt(b: np.ndarray, x: np.ndarray, padlen: int) -> np.ndarray:
    """Zero-phase-FIR (a = [1]) wie `scipy.signal.filtfilt(b, [1], x, padlen=padlen)`: ungerade Fortsetzung, stationärer Anfangszustand.

    Gerechnet als Faltung per FFT (`oaconvolve`) statt Abtastpunkt für Abtastpunkt; bei 2001 Taps etwa zehnmal schneller, gleich bis auf
    Rundung (relativ rund 1e-12). Der stationäre Anfangszustand eines FIR heißt: vor dem ersten Wert stand immer schon dieser Wert.
    Mit NaN/inf im Signal wird wie bisher mit `lfilter` gerechnet, die FFT würde sie über ganze Blöcke verteilen."""
    b = np.asarray(b, float)
    ext = np.concatenate([2 * x[0] - x[padlen:0:-1], x, 2 * x[-1] - x[-2:-padlen - 2:-1]])

    finite = bool(np.isfinite(ext).all())

    def once(e):
        if not finite:
            return lfilter(b, [1.0], e, zi=np.cumsum(b[::-1])[::-1][1:] * e[0])[0]
        return oaconvolve(np.concatenate([np.full(len(b) - 1, e[0]), e]), b, mode='valid')

    return once(once(ext)[::-1])[::-1][padlen:-padlen]


def fir_bandpass(signals: list, fs: int = FS,
                 hp_cutoff: float = HP_CUTOFF, hp_taps: int | None = HP_TAPS,
                 lp_cutoff: float = LP_CUTOFF, lp_taps: int = LP_TAPS) -> list:
    """
    Zweistufiger FIR-Filter: Hochpass → Tiefpass (zero-phase via filtfilt).

    Returns
    -------
    list of np.ndarray, gleiche Reihenfolge wie Eingabe.
    """
    if hp_taps is None:
        hp_taps = hp_taps_for(fs)
    fir_hp = firwin(hp_taps, hp_cutoff, pass_zero=False, fs=fs)
    fir_lp = firwin(lp_taps, lp_cutoff, pass_zero=True,  fs=fs)
    out = []
    for s in signals:
        # padlen: bei kurzen Aufnahmen (10 s bei 500 Hz) ist der Standardwert 3*Taps länger als das Signal
        s_hp   = _fir_filtfilt(fir_hp, s, min(3 * hp_taps, len(s) - 1))
        s_filt = _fir_filtfilt(fir_lp, s_hp, min(3 * len(fir_lp), len(s_hp) - 1))
        out.append(s_filt)
    _log.info("FIR: HP %s Hz (%s Taps) -> LP %s Hz (%s Taps)", hp_cutoff, hp_taps, lp_cutoff, lp_taps)
    return out


# Filter für die ANNOTATION (Wellengrenzen). LUDB-Neuvalidierung (2026-10-12):
# 0.5 Hz ist für T_on nicht nichtunterlegen (Untergrenze ΔF1 −3.3 pp), daher läuft die Annotation weiter auf dem
# Legacy-Hochpass, die Geometrie (Winkel, Flächen, Grundlinie) auf dem 0.5-Hz-Signal (Standard von `filter_pipeline`).
ANNOTATION_HP = dict(hp_cutoff=1.5, hp_taps=201)


def filter_pipeline_dual(signals: list, fs: int = FS, use_zapline: bool = True,
                         fline: float = FLINE, nremove_zap: int = NREMOVE_ZAP,
                         lp_cutoff: float = LP_CUTOFF, lp_taps: int = LP_TAPS):
    """ZapLine einmal, danach zwei Hochpässe: (Signale für die Annotation, Signale für die Geometrie).

    Annotation: `ANNOTATION_HP` (1.5 Hz, 201 Taps). Geometrie: Standard (0.5 Hz, fs-skalierte Taps).
    """
    if use_zapline:
        signals = zapline(signals, fs=fs, fline=fline, nremove=nremove_zap)
    ann = fir_bandpass(signals, fs=fs, lp_cutoff=lp_cutoff, lp_taps=lp_taps, **ANNOTATION_HP)
    geo = fir_bandpass(signals, fs=fs, lp_cutoff=lp_cutoff, lp_taps=lp_taps)
    return ann, geo


def filter_pipeline(signals: list, fs: int = FS,
                    fline: float = FLINE, nremove_zap: int = NREMOVE_ZAP,
                    hp_cutoff: float = HP_CUTOFF, hp_taps: int | None = HP_TAPS,
                    lp_cutoff: float = LP_CUTOFF, lp_taps: int = LP_TAPS,
                    use_zapline: bool = True) -> list:
    """
    Vollständige Filterpipeline: (optional ZapLine) → FIR HP → FIR LP.

    Parameters
    ----------
    signals : list[np.ndarray]
        Rohe Signalarrays, beliebige Kanalanzahl.
    use_zapline : bool
        True (Default) = ZapLine (Netzfrequenz-Entfernung via DSS) läuft
        vor dem FIR-Bandpass, wie ursprünglich. False = ZapLine wird
        komplett übersprungen, es läuft nur noch der FIR-Bandpass. Sinnvoll
        z. B. wenn die Aufnahme kaum Netzbrumm enthält oder `meegkit`/DSS
        bei einer bestimmten Aufnahme Artefakte statt Verbesserung bringt.

    Returns
    -------
    list[np.ndarray], gefiltert, gleiche Reihenfolge.
    """
    if use_zapline:
        signals = zapline(signals, fs=fs, fline=fline, nremove=nremove_zap)
    signals = fir_bandpass(signals, fs=fs,
                           hp_cutoff=hp_cutoff, hp_taps=hp_taps,
                           lp_cutoff=lp_cutoff, lp_taps=lp_taps)
    return signals
