"""Atemfrequenz: Suchbereich nach Herzfrequenz, Kombination (CCA), Bestätigung, Prüfung (vcgsuite.hrv.respiration).

Alle Daten simuliert (tests/beat_sim.py), Begründungen in docs/atemfrequenz.md. Die Szenarien entsprechen denen, mit
denen die Verfahren in der App ausgewählt wurden: hohe Herzfrequenz mit Blutdruckwelle (Belastung), Ruhe mit
langsamer Atmung, Grenzfall HF 115 bei 6/min.
"""

import numpy as np
import pandas as pd
import pytest

from vcgsuite import estimate_resp_rate as top_level_estimate
from vcgsuite.hrv.respiration import (AGREE_BPM, EDR_HIGHPASS_HZ, PRQ_MAX, PRQ_MIN, CcaResult, cca_channels,
                                      cca_grid, cca_resp_rate, choose_resp_rate, edr_series, estimate_resp_rate,
                                      heart_rate_track, hr_band_weight, hr_fits, hr_resp_band, resp_scalogram,
                                      theta_wraps, window_ridge_rate, window_theta_wraps)
from beat_sim import synth_beats

# HF 120, Atmung 24/min, schwache RSA, starke Blutdruckwelle, verrauschte Amplitude (wie bei Belastung).
NOISY = dict(hr=120, f_resp=0.4, rsa_ms=6, mayer_ms=25, amp_mod=0.06, amp_noise=0.12, amp_drift=0.1, amp_mayer=0.2,
             hrv_ms=6)
# Grenzfall: HF 115, Atmung 6/min liegt knapp unter dem Suchbereich (HF/16 = 7,2/min) und wird nur gedämpft.
EDGE = dict(hr=115, f_resp=0.10, rsa_ms=30, mayer_ms=10, hrv_ms=8)
WINDOWS = [(40, 100), (100, 160), (160, 220)]


def _cca(rpm):
    return CcaResult(rpm=rpm, rho1=0.8, rho2=0.5, grid=np.array([rpm]), score=np.array([1.0]),
                     channels=("RR_interval", "QRS_amp"), window=(0, 60), hr_bpm=None)


def _ridge_rates(df, channel="QRS_amp", hr_adaptive=True):
    t, sig = edr_series(df, channel)
    s = resp_scalogram(t, sig, heart_rate_track(df, t) if hr_adaptive else None)
    return np.array([window_ridge_rate(s, a, b) * 60 for a, b in WINDOWS]), s


# ── Suchbereich nach Herzfrequenz ─────────────────────────────────────────

def test_hr_band_examples():
    lo, hi = hr_resp_band(120)
    assert lo * 60 == pytest.approx(120 / PRQ_MAX) == pytest.approx(7.5)
    assert hi * 60 == pytest.approx(120 / PRQ_MIN) == pytest.approx(48)
    lo, hi = hr_resp_band(np.array([70.0]))
    assert lo[0] * 60 == pytest.approx(4.375) and hi[0] * 60 == pytest.approx(28)


def test_heart_rate_track_follows_rr():
    df, _ = synth_beats(duration=200, hr=110, hr_drift_bpm=1.0, seed=1)
    t = np.arange(10, 190, 0.25)
    hr = heart_rate_track(df, t)
    assert hr.shape == t.shape and np.all(np.abs(hr - 110) < 6)
    assert heart_rate_track(df.drop(columns="RR_interval"), t) is None


def test_hr_weight_damps_blood_pressure_wave_at_high_hr():
    f = np.array([0.1, 0.4])                      # Blutdruckwelle 6/min, Atmung 24/min
    w120 = hr_band_weight(f, 120.0)[:, 0]
    w65 = hr_band_weight(f, 65.0)[:, 0]
    assert w120[1] > 0.9 and w120[0] < 0.2        # HF 120: 6/min stark gedämpft, 24/min frei
    assert w65[0] > 0.3                           # HF 65: 6/min am Rand, weiche Flanke dämpft nur wenig
    W = hr_band_weight(f, np.array([65.0, 120.0, 120.2]))
    assert W.shape == (2, 3) and np.allclose(W[:, 1], W[:, 2])      # auf 0,5/min gerundet


def test_hr_fits():
    """2,5 bis 16 Schläge je Atemzug: HF 120 -> 7,5 bis 48/min (Grenzen eingeschlossen)."""
    assert hr_fits(24.0, 120.0) and hr_fits(7.5, 120.0) and hr_fits(48.0, 120.0)
    assert hr_fits(6.0, 120.0) is False and hr_fits(50.0, 120.0) is False
    assert hr_fits(None, 120.0) is None and hr_fits(6.0, None) is None and hr_fits(6.0, float("nan")) is None


# ── Ridge mit Suchbereich ─────────────────────────────────────────────────

def test_edr_series_highpass_defaults():
    df, _ = synth_beats(duration=120, seed=0)
    t, y = edr_series(df, "RR_derived")
    assert np.allclose(np.diff(t), 0.25) and abs(y.mean()) < 0.05 * y.std()          # Drift entfernt
    assert EDR_HIGHPASS_HZ["RR_derived"] == 0.05                    # nicht 0,15 Hz wie EDR_CONFIG (langsame Atmung)
    with pytest.raises(ValueError):
        edr_series(df, "Rpeak_r")
    with pytest.raises(ValueError):
        edr_series(df.head(10), "QRS_amp")


def test_ridge_finds_breathing_at_high_hr_only_with_band():
    """Ohne Suchbereich landet der Ridge der Amplitude bei der Blutdruckwelle (~6/min), mit ihm bei der Atmung."""
    df, true = synth_beats(hr=120, f_resp=0.4, rsa_ms=6, mayer_ms=25, amp_mod=0.10, amp_noise=0.08, amp_mayer=0.2,
                           seed=0)
    fixed, s0 = _ridge_rates(df, hr_adaptive=False)
    adapt, s = _ridge_rates(df)
    assert np.median(fixed) < 10 and np.all(np.abs(adapt - np.median(true)) <= 2)
    assert s0.band is None and s.band is not None and np.all(s.band[0] * 60 > 6.5)


def test_ridge_keeps_slow_breathing_at_rest():
    df, _ = synth_beats(hr=65, f_resp=0.1, rsa_ms=60, mayer_ms=15, seed=0)
    for ch in ("QRS_amp", "RR_derived"):
        r, _ = _ridge_rates(df, ch)
        assert np.all(np.abs(r - 6.0) <= 1), ch


def test_ridge_tolerates_edge_case_in_amplitude():
    """HF 115 bei 6/min: weiche Flanken (2. Ordnung) dämpfen nur, die Amplitude findet die Atmung trotzdem."""
    df, _ = synth_beats(hr=115, f_resp=0.1, rsa_ms=15, mayer_ms=10, amp_mod=0.12, seed=0)
    r, _ = _ridge_rates(df)
    assert np.all(np.abs(r - 6.0) <= 1)


def test_wavelet_range_extends_for_fast_breathing():
    df, _ = synth_beats(hr=110, f_resp=0.6, rsa_ms=5, mayer_ms=20, seed=0)
    fixed, s0 = _ridge_rates(df, hr_adaptive=False)
    adapt, s = _ridge_rates(df)
    assert s0.freqs[-1] == pytest.approx(0.5) and s.freqs[-1] > 0.75     # HF 110: Suchbereich bis 44/min
    assert np.median(np.abs(fixed - 36)) > 5 and np.all(np.abs(adapt - 36) <= 2)


def test_wavelet_range_unchanged_below_75_bpm():
    df, _ = synth_beats(duration=200, hr=70, seed=3)
    _, s = _ridge_rates(df)
    assert s.freqs[-1] == pytest.approx(0.5) and s.band is not None


# ── Kombination (CCA) ─────────────────────────────────────────────────────

def test_cca_finds_breathing_at_high_hr_only_with_band():
    """Verrauschte Amplitude bei HF 120: mit Suchbereich trifft die Kombination die Atmung (24/min), ohne fällt sie
    auf die Blutdruckwelle (~6/min), die in RR und etwas in der Amplitude steckt."""
    df, _ = synth_beats(**NOISY, seed=0)
    for w in WINDOWS:
        c = cca_resp_rate(df, w, hr_bpm=120.0)
        assert abs(c.rpm - 24) <= 2 and c.rho1 > 0.3 and c.rho1 >= c.rho2
        assert c.channels == ("RR_interval", "QRS_amp")
        assert c.score.max() == pytest.approx(1.0) and len(c.grid) == len(c.score)
    fixed = [cca_resp_rate(df, w, hr_bpm=120.0, hr_adaptive=False).rpm for w in WINDOWS]
    assert max(fixed) < 10


def test_cca_slow_breathing_at_rest():
    df, _ = synth_beats(hr=65, f_resp=0.1, rsa_ms=80, mayer_ms=15, seed=1)
    assert abs(cca_resp_rate(df, (60, 120), hr_bpm=65.0).rpm - 6) <= 1


def test_cca_grid_follows_heart_rate():
    assert cca_grid(70.0)[-1] == pytest.approx(30)                  # Ridge-Bereich 0,05-0,5 Hz
    assert cca_grid(120.0)[-1] == pytest.approx(48)                 # HF/2,5
    assert cca_grid(120.0, hr_adaptive=False)[-1] == pytest.approx(30)
    assert cca_grid(None)[0] == pytest.approx(3) and np.allclose(np.diff(cca_grid(None)), 0.25)


def test_cca_channels_follow_the_recording():
    assert cca_channels(["Time", "RR_interval", "RR_derived", "QRS_amp"]) == ("RR_interval", "QRS_amp")
    easi = ["Time", "RR_interval", "RR_derived", "Rpeak_r", "Rpeak_ca"]
    assert cca_channels(easi) == ("RR_interval", "Rpeak_r", "Rpeak_ca")
    assert cca_channels(easi, rotation=False) == ("RR_interval", "Rpeak_r")    # θ springt: Rotation draußen
    assert cca_channels(["Time", "RR_interval", "RR_derived"]) == ()


def test_cca_none_without_amplitude_or_short_window():
    df, _ = synth_beats(duration=120, seed=2)
    assert cca_resp_rate(df.drop(columns="QRS_amp"), (20, 80), 70.0) is None
    assert cca_resp_rate(df, (20, 35), 70.0) is None                # kürzer als 20 s
    assert cca_resp_rate(df, (20, 80), 70.0, channels=("QRS_amp",)) is None


@pytest.mark.parametrize("rot", [dict(rot_mod=0.10, rot_noise=0.05),                    # gut
                                 dict(rot_mod=0.04, rot_noise=0.12, rot_drift=0.1),     # verrauscht
                                 dict(rot_mod=1e-6, rot_noise=0.05)])                   # ohne Atemsignal
def test_rotation_in_combination_does_not_hurt(rot):
    """Rotation als drittes Signal: die Kombination bleibt bei der Atmung, auch im Grenzfall HF 115 bei 6/min. Mit dem
    alten Wert ρ1·(ρ2 + 0,3) fiel der Grenzfall hier auf 0-48 % (Simulation, docs/atemfrequenz.md)."""
    for kw, f in ((NOISY, 24), (EDGE, 6)):
        df, _ = synth_beats(**kw, **rot, seed=0)
        for w in ((40, 100), (160, 220)):
            c = cca_resp_rate(df, w, hr_bpm=kw["hr"])
            assert c.channels == ("RR_interval", "QRS_amp", "Rpeak_ca") and abs(c.rpm - f) <= 2


# ── Wahl, Bestätigung, Prüfung ────────────────────────────────────────────

@pytest.mark.parametrize("source, ridge, cca, used, rpm, agree", [
    ("cca", 23.0, 24.0, "cca", 24.0, True),                         # Kombination, vom Ridge bestätigt
    ("cca", 6.5, 24.0, "cca", 24.0, False),                         # uneinig: trotzdem die Kombination (kein Mittel)
    ("cca", None, 24.0, "cca", 24.0, None),
    ("cca", 23.0, None, "ridge", 23.0, None),                       # Kombination nicht möglich: Ridge als Ersatz
    ("cca", None, None, None, None, None),
    ("ridge", 6.5, 24.0, "ridge", 6.5, False),                      # ein Signal: wie gewählt, auch wenn uneinig
    ("ridge", 23.0, 24.0, "ridge", 23.0, True),
    ("ridge", None, 24.0, None, None, None),                        # gewähltes Signal ohne Ridge: kein Ersatz
    ("manual", 23.0, 24.0, "manual", 12.0, True),
])
def test_choose_resp_rate(source, ridge, cca, used, rpm, agree):
    r = choose_resp_rate(source, ridge, None if cca is None else _cca(cca), manual_rpm=12.0)
    assert r.used == used and r.agree == agree and r.hr_ok is None
    assert (r.rpm is None and rpm is None) or r.rpm == pytest.approx(rpm)
    assert r.f_resp == (None if rpm is None else pytest.approx(rpm / 60))


def test_agree_threshold_is_inclusive():
    assert choose_resp_rate("cca", 20.0, _cca(20.0 + AGREE_BPM)).agree is True
    assert choose_resp_rate("cca", 20.0, _cca(20.0 + AGREE_BPM + 0.25)).agree is False


def test_heart_rate_check_runs_for_every_source():
    r = choose_resp_rate("manual", None, None, 6.0, hr_bpm=120.0)
    assert r.hr_ok is False and r.beats_per_breath == pytest.approx(20.0)
    assert choose_resp_rate("cca", 23.0, _cca(24.0), hr_bpm=120.0).hr_ok is True
    with pytest.raises(ValueError):
        choose_resp_rate("auto", 23.0, None)


# ── in einem Aufruf ───────────────────────────────────────────────────────

def test_estimate_resp_rate_high_hr():
    df, _ = synth_beats(**NOISY, seed=1)
    r = estimate_resp_rate(df, (40, 100))
    assert r.source == "cca" and r.used == "cca" and abs(r.rpm - 24) <= 2 and r.hr_ok is True
    assert r.channel == "QRS_amp" and abs(r.hr_bpm - 120) < 5 and r.beats_per_breath == pytest.approx(r.hr_bpm / r.rpm)
    assert r.scalogram is not None and r.scalogram.band is not None and r.ridge_rpm is not None
    off = estimate_resp_rate(df, (40, 100), hr_adaptive=False)
    assert off.rpm < 10 and off.hr_ok is False                      # ohne Suchbereich: Blutdruckwelle, Prüfung schlägt an


def test_estimate_resp_rate_rest_is_confirmed():
    df, _ = synth_beats(hr=65, f_resp=0.1, rsa_ms=80, mayer_ms=15, rot_mod=0.1, seed=1)
    r = estimate_resp_rate(df, (40, 100))
    assert r.cca.channels == ("RR_interval", "QRS_amp", "Rpeak_ca")
    assert abs(r.rpm - 6) <= 1 and r.agree is True and r.hr_ok is True
    rr = estimate_resp_rate(df, (40, 100), source="ridge", channel="RR_derived")
    assert rr.used == "ridge" and rr.channel == "RR_derived" and abs(rr.rpm - 6) <= 1
    assert estimate_resp_rate(df, (40, 100), rotation=False).cca.channels == ("RR_interval", "QRS_amp")
    m = estimate_resp_rate(df, (40, 100), source="manual", manual_rpm=9.0)
    assert m.used == "manual" and m.rpm == 9.0


def test_estimate_resp_rate_whole_recording_and_top_level_export():
    df, _ = synth_beats(duration=150, hr=70, f_resp=0.25, seed=4)
    r = top_level_estimate(df)
    assert r.cca.window[0] == pytest.approx(df["Time"].iloc[0], abs=0.3) and abs(r.rpm - 15) <= 2
    with pytest.raises(ValueError):
        estimate_resp_rate(df, source="both")


# ── Rotation: θ-Sprung bei ±180° ──────────────────────────────────────────

def test_theta_wraps():
    assert not theta_wraps(np.radians([170, 175, 179, 176]))
    assert theta_wraps(np.radians([175, 179, -179, -175]))          # kreuzt ±180°
    assert not theta_wraps(np.radians([-10, 0, 10, np.nan, 5]))
    assert not theta_wraps(np.array([1.0]))


def test_window_theta_wraps_from_heart_vector():
    """θ = atan2(Y, X) am R-Gipfel: Herzvektor nahe -X kippt bei ±180°, nahe +X nicht."""
    fs = 100.0
    t = np.arange(0, 60, 1 / fs)
    tr = np.arange(1.0, 59.0, 0.8)
    wobble = 0.1 * np.sin(2 * np.pi * 0.25 * t)
    ann = pd.DataFrame({"t_R_peak+": tr})
    minus_x = pd.DataFrame({"Time": t, "X": -np.ones_like(t), "Y": wobble, "Z": 0 * t})
    plus_x = minus_x.assign(X=np.ones_like(t))
    assert window_theta_wraps(ann, minus_x, (0, 60)) is True
    assert window_theta_wraps(ann, plus_x, (0, 60)) is False
    assert window_theta_wraps(ann, minus_x, (10, 10.5)) is False                 # zu wenige Schläge
    assert window_theta_wraps(None, minus_x, (0, 60)) is False
    assert window_theta_wraps(ann, minus_x.drop(columns="Y"), (0, 60)) is False
