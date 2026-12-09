"""HRV-Aufbereitung und Kennwerte (vcgsuite.hrv)."""

import numpy as np

from vcgsuite.hrv.prep import build_rr_dataframe
import pandas as pd

from vcgsuite.hrv.helpers import compute_hrv_full, compute_rsa_amplitude, compute_rsa_hf_power


def test_build_rr_dataframe_has_expected_columns(df_r):
    df_rr = build_rr_dataframe(df_r)
    for col in ("Time", "RR_interval", "Rpeak_ca", "Rpeak_r", "RR_derived"):
        assert col in df_rr.columns
    assert len(df_rr) == len(df_r)
    assert not df_rr["RR_interval"].isna().any(), "RR_ms wird interpoliert/ge-ffill/bfill"


def test_compute_hrv_full_returns_plausible_values(df_r):
    df_rr = build_rr_dataframe(df_r)
    hrv = compute_hrv_full(df_rr["RR_interval"].to_numpy())

    for key in ("mean_rr", "mean_hr", "sdnn", "rmssd", "pnn50",
                "SD1", "SD2", "SI", "PNS_index", "SNS_index"):
        assert key in hrv

    assert 30 <= hrv["mean_hr"] <= 220
    assert hrv["sdnn"] >= 0
    assert hrv["rmssd"] >= 0
    assert np.isfinite(hrv["SI"])


def test_rsa_units_ms_and_ms2():
    """RR_interval ist in s; Amplitude muss in ms, HF-Power in ln(ms²) herauskommen (Regression 2026-10-07)."""
    f, amp_s = 0.2, 0.05                                   # 12 bpm, 50 ms Halbamplitude
    t = np.cumsum(np.full(300, 0.8))
    rr = 0.8 + amp_s * np.sin(2 * np.pi * f * t)
    df_rr_w = pd.DataFrame({"Time": t, "RR_interval": rr})
    # Einheitenprüfung; max−min über den ganzen Datensatz nimmt Filter-Randüberschwinger mit (~55 statt 50 ms)
    assert 40.0 < compute_rsa_amplitude(df_rr_w, f) < 60.0
    # Sinus mit Amplitude 50 ms hat die mittlere Leistung 50²/2 = 1250 ms²
    assert abs(compute_rsa_hf_power(df_rr_w, f) - np.log(1250.0)) < 0.3
