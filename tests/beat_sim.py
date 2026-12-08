"""Simulierte Schlagtabelle (wie ``df_rr`` aus ``build_rr_dataframe``) mit bekannter Atemfrequenz.

Für die Tests der Atemfrequenz (``vcgsuite.hrv.respiration``). Gleicher Simulator wie in der Desktop-App
(``ecg-breathing-app``, tests/synth.py und tools/edr_vergleich.py), damit die Zahlen in docs/atemfrequenz.md
nachvollziehbar bleiben. Keine echten Messdaten (personenbezogen).

Bausteine je Schlag:
- RR: Herzfrequenz ``hr`` (langsam driftend) + RSA bei der Atemfrequenz + Blutdruckwelle (Mayer-Welle, schmalbandig um
  ``mayer_hz``) + HRV-Rauschen.
- Amplitude ``QRS_amp``: Atemmodulation mit eigener Phase, Messrauschen, Drift, optional ein Anteil der Blutdruckwelle.
- Rotation ``Rpeak_ca`` (nur mit ``rot_mod``): Atemmodulation mit eigener Phase, Rauschen, Drift; ``rot_fold`` bildet
  den θ-Sprung bei ±180° nach (gleichgerichtet: doppelte Atemfrequenz).
"""

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt


def band_noise(rng, n, fs, lo, hi, rms):
    """Bandbegrenztes Rauschen (Butterworth 2. Ordnung) mit Effektivwert ``rms``; ``lo=0`` = Tiefpass."""
    sos = butter(2, [lo / (fs / 2), hi / (fs / 2)] if lo else hi / (fs / 2), btype="band" if lo else "low",
                 output="sos")
    x = sosfiltfilt(sos, rng.standard_normal(n))
    return x / (x.std() + 1e-12) * rms


def synth_beats(duration=300.0, hr=70.0, f_resp=0.25, rsa_ms=40.0, mayer_ms=20.0, mayer_hz=0.1, hrv_ms=10.0,
                amp_mod=0.10, amp_noise=0.05, amp_drift=0.05, amp_mayer=0.0, resp_jitter=0.05, hr_drift_bpm=3.0,
                seed=0, fs=20.0, rot_mod=None, rot_noise=0.05, rot_drift=0.05, rot_fold=False):
    """-> (df_rr mit ``Time``, ``RR_interval``, ``RR_derived``, ``QRS_amp`` [, ``Rpeak_ca``], wahre Atemfrequenz
    [1/min] je Schlag). ``f_resp`` in Hz oder als Funktion t -> Hz."""
    rng = np.random.default_rng(seed)
    t = np.arange(0, duration + 30, 1 / fs)
    n = len(t)
    fr = np.array([f_resp(x) for x in t]) if callable(f_resp) else np.full(n, float(f_resp))
    fr = fr * (1 + band_noise(rng, n, fs, 0, 0.02, resp_jitter))
    ph = 2 * np.pi * np.cumsum(fr) / fs
    h = float(hr) + band_noise(rng, n, fs, 0, 0.01, hr_drift_bpm)
    mayer = band_noise(rng, n, fs, mayer_hz - 0.02, mayer_hz + 0.02, mayer_ms / 1000 / np.sqrt(2)) if mayer_ms else 0 * t
    rr_t = 60.0 / h + rsa_ms / 1000 * np.sin(ph) + mayer + band_noise(rng, n, fs, 0, 0.5, hrv_ms / 1000)
    beats, tb = [], 1.0
    while tb < duration:
        beats.append(tb)
        tb += rr_t[int(tb * fs)]
    tb = np.array(beats)
    k = (tb * fs).astype(int)
    rr = np.diff(tb, prepend=tb[0] - rr_t[k[0]])
    amp = (1 + amp_mod * np.sin(ph[k] + 1.0) + amp_mayer * mayer[k] / (mayer_ms / 1000 + 1e-9) * 0.5
           + amp_noise * rng.standard_normal(len(tb)) + band_noise(rng, n, fs, 0, 0.02, amp_drift)[k])
    df = pd.DataFrame({"Time": tb, "RR_interval": rr, "RR_derived": rr, "QRS_amp": amp})
    if rot_mod:                     # nach allen anderen Zufallszahlen: die übrigen Spalten bleiben gleich
        s_r = np.abs(np.sin(ph[k] + 2.0)) if rot_fold else np.sin(ph[k] + 2.0)
        df["Rpeak_ca"] = (1 + rot_mod * s_r + rot_noise * rng.standard_normal(len(tb))
                          + band_noise(rng, n, fs, 0, 0.02, rot_drift)[k])
    return df, fr[k] * 60
