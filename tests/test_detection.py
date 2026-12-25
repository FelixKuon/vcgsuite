"""R-Peak- und R-Turn-Detektion (vcgsuite.detection)."""

import numpy as np
import pandas as pd
import pytest
from scipy.signal import find_peaks

from vcgsuite.detection import detect_r_peaks, detect_r_turn


def test_r_peaks_found_in_plausible_physiological_range(r_peaks, df_kinematics):
    r_peak_times, r_peak_values = r_peaks
    duration_s = df_kinematics["Time"].iloc[-1] - df_kinematics["Time"].iloc[0]

    assert len(r_peak_times) == len(r_peak_values)
    # Großzügiger Bereich (30-220 bpm), um auf jeder halbwegs plausiblen
    # Ruhe-/Belastungs-EKG-Aufnahme robust zu bleiben, ohne die Detektion
    # selbst zu überprüfen (das ist kein Algorithmus-Genauigkeitstest).
    bpm = len(r_peak_times) / (duration_s / 60.0)
    assert 30 <= bpm <= 220, f"Unrealistische Herzfrequenz: {bpm:.1f} bpm"


def test_r_peak_times_are_monotonic(r_peaks):
    r_peak_times, _ = r_peaks
    assert np.all(np.diff(r_peak_times) > 0)


def test_r_turn_follows_r_peak(r_peaks, r_turn):
    r_peak_times, _ = r_peaks
    r_turn_times, _ = r_turn
    assert len(r_turn_times) == len(r_peak_times)

    valid = ~np.isnan(r_turn_times)
    assert valid.sum() > 0, "Kein einziger R_turn gefunden"
    # R_turn liegt per Definition 5-13 ms nach R_peak (Default-Suchfenster).
    delta_ms = (r_turn_times[valid] - r_peak_times[valid]) * 1000
    assert np.all(delta_ms >= 4.9)
    assert np.all(delta_ms <= 13.1)


def test_r_turn_equals_full_mask():
    """Fenster per `searchsorted` statt Maske über das ganze Signal: dieselben Zeitpunkte."""
    rng = np.random.default_rng(0)
    t, sig = np.arange(5000) / 500.0, rng.random(5000)
    r = np.sort(rng.uniform(0, t[-1] + 0.01, 60))
    got, values = detect_r_turn(pd.DataFrame({"Time": t, "A_abs": sig}), r)
    for rp, g, v in zip(r, got, values):
        m = (t >= rp + 0.005) & (t <= rp + 0.013)
        assert (np.isnan(g) and m.sum() < 2) or (g, v) == (t[m][np.argmin(sig[m])], sig[m].min())


# ── Mindestabstand nach dem örtlichen Takt ────────────────────────────────

def _beats(rr, fs=250, t_wave=0.5, seed=0):
    """Künstliches A_abs aus Schlagabständen `rr` [s]: R-Zacken (Höhe 1 +- 5 %), T-Wellen 0.32*sqrt(RR) später mit `t_wave` x R-Höhe, Rauschen."""
    rng = np.random.default_rng(seed)
    r = 1.0 + np.r_[0.0, np.cumsum(rr)]
    t = np.arange(int((r[-1] + 1.5) * fs)) / fs
    a = 0.02 * np.abs(rng.standard_normal(len(t)))
    for x, d in zip(r, np.r_[rr, rr[-1]]):
        a += (1 + 0.05 * rng.standard_normal()) * np.exp(-0.5 * ((t - x) / 0.012) ** 2)
        a += t_wave * np.exp(-0.5 * ((t - x - 0.32 * np.sqrt(d)) / 0.02) ** 2)
    return pd.DataFrame({"Time": t, "A_abs": a}), r


def _assert_same_beats(found, r):
    assert len(found) == len(r)
    np.testing.assert_allclose(found, r, atol=0.02)


@pytest.mark.parametrize("fs", [250, 500])
@pytest.mark.parametrize("bpm", [45, 60, 80, 97, 130, 155, 180, 200, 220])
def test_every_beat_once_at_any_rate(bpm, fs):
    """Bis 0.5.0 fehlte über 150/min jeder zweite Schlag; bei langsamem Puls liegt die T-Spitze 300-370 ms nach R und darf nicht zählen."""
    rr = 60 / bpm * (1 + 0.02 * np.random.default_rng(bpm).standard_normal(int(bpm / 2)))
    df, r = _beats(rr, fs)
    _assert_same_beats(detect_r_peaks(df)[0], r)
    old = detect_r_peaks(df, min_rr_ms=400.0)[0]
    if bpm < 100:
        np.testing.assert_array_equal(detect_r_peaks(df)[0], old)
    elif bpm >= 155:
        assert len(old) < 0.6 * len(r)


def test_short_fast_episode_in_slow_rhythm():
    """10 s mit 190/min zwischen 60/min: der Abstand folgt dem Takt vor Ort, die T-Wellen davor und danach bleiben draußen."""
    df, r = _beats(np.r_[np.full(30, 1.0), np.full(32, 60 / 190), np.full(30, 1.0)])
    _assert_same_beats(detect_r_peaks(df)[0], r)


def test_irregular_fast_rhythm():
    """Vorhofflimmern um 160/min (Abstände 290-460 ms)."""
    df, r = _beats(np.random.default_rng(3).uniform(0.29, 0.46, 80), t_wave=0.3)
    _assert_same_beats(detect_r_peaks(df)[0], r)


def test_fixed_distance_is_find_peaks():
    """Eine Zahl gilt fest für die ganze Aufnahme, 400 rechnet wie bis 0.5.0."""
    df, _ = _beats(np.random.default_rng(4).uniform(0.3, 0.9, 60))
    a = df["A_abs"].to_numpy()
    h = pd.Series(a).rolling(2500, center=True, min_periods=1250).quantile(0.95).bfill().ffill().to_numpy()
    for ms, n in ((400.0, 100), (250.0, 62)):
        want, _ = find_peaks(a, distance=n, height=h, prominence=0.3 * h)
        np.testing.assert_array_equal(detect_r_peaks(df, min_rr_ms=ms)[0], df["Time"].to_numpy()[want])


def test_few_beats():
    """Zu wenige Zacken für einen Takt: Abstand 400 ms wie bisher."""
    a = np.zeros(6 * 250)
    a[[250, 330, 1000]] = 1.0, 0.8, 1.0                                       # 320 ms nach der ersten eine niedrigere
    df = pd.DataFrame({"Time": np.arange(len(a)) / 250, "A_abs": a})
    np.testing.assert_allclose(detect_r_peaks(df)[0], [1.0, 4.0])
