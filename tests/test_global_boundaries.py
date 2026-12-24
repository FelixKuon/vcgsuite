"""Optionale globale Wellengrenzen Q3/T3 (vcgsuite.annotation.global_boundaries)."""

import numpy as np
import pytest

from vcgsuite.annotation import add_global_boundaries, p_wave_m3, qrs_bounds_q3, t_off_t3

FS = 500.0


def _gauss(t, mu, sigma):
    return np.exp(-0.5 * ((t - mu) / sigma) ** 2)


@pytest.fixture(scope="module")
def synthetic():
    """10 s, RR 1 s: nicht ebene QRS-Schleife aus drei Gauß-Anteilen, T-Welle als Gauß-Bogen (σ 40 ms) bei R + 300 ms."""
    t = np.arange(0, 10, 1 / FS)
    R = 0.6 + np.arange(9) * 1.0
    u = np.eye(3)
    uT = np.array([0.6, 0.6, 0.53]) / np.linalg.norm([0.6, 0.6, 0.53])
    V = np.zeros((len(t), 3))
    for r in R:
        V += 1.0 * _gauss(t, r, 0.012)[:, None] * u[0] + 0.6 * _gauss(t, r + 0.015, 0.010)[:, None] * u[1]
        V -= 0.3 * _gauss(t, r - 0.015, 0.008)[:, None] * u[2]
        V += 0.3 * _gauss(t, r + 0.300, 0.040)[:, None] * uT
        V += 0.12 * _gauss(t, r - 0.150, 0.015)[:, None] * np.array([0.5, 0.8, 0.33])   # P-Welle, Spitze bei R − 150 ms
    V += np.random.default_rng(0).normal(0, 1e-4, V.shape)
    return t, V, R


def test_q3_brackets_r_peak(synthetic):
    t, V, R = synthetic
    qq = qrs_bounds_q3(t, V, R, FS)
    assert np.isfinite(qq).all()
    assert np.all(qq[:, 0] < R - 0.01) and np.all(qq[:, 0] > R - 0.08)
    assert np.all(qq[:, 1] > R + 0.02) and np.all(qq[:, 1] < R + 0.10)


def test_t3_matches_tangent_of_gaussian(synthetic):
    # Tangente am steilsten Punkt (μ + σ) eines Gauß-Bogens schneidet null bei μ + 2σ; 20-ms-Glättung: σ' = √(σ² + w²/12)
    t, V, R = synthetic
    to = t_off_t3(t, V, R, FS)
    sigma_eff = np.sqrt(0.040 ** 2 + 0.020 ** 2 / 12)
    expected = R + 0.300 + 2 * sigma_eff
    np.testing.assert_allclose(to[:-1], expected[:-1], atol=0.006)


def test_m3_finds_p_wave(synthetic):
    t, V, R = synthetic
    q = qrs_bounds_q3(t, V, R, FS)[:, 0]
    to = t_off_t3(t, V, R, FS)
    res = np.array([p_wave_m3(t, V, qq, pr, FS) for qq, pr in zip(q[1:], to[:-1])])
    assert np.isfinite(res).all()
    np.testing.assert_allclose(res[:, 1], R[1:] - 0.150, atol=0.006)          # Spitze
    assert np.all(res[:, 0] < res[:, 1]) and np.all(res[:, 1] < res[:, 2]) and np.all(res[:, 2] < q[1:])


def test_rotation_invariance(synthetic):
    t, V, R = synthetic
    Q, _ = np.linalg.qr(np.random.default_rng(1).normal(size=(3, 3)))
    Vr = V @ Q.T
    np.testing.assert_allclose(qrs_bounds_q3(t, Vr, R, FS), qrs_bounds_q3(t, V, R, FS), atol=1e-12)
    np.testing.assert_allclose(t_off_t3(t, Vr, R, FS), t_off_t3(t, V, R, FS), atol=1e-9)
    q, to = qrs_bounds_q3(t, V, R, FS)[:, 0], t_off_t3(t, V, R, FS)
    pa = [p_wave_m3(t, V, a, b, FS) for a, b in zip(q[1:], to[:-1])]
    pb = [p_wave_m3(t, Vr, a, b, FS) for a, b in zip(q[1:], to[:-1])]
    np.testing.assert_allclose(np.array(pb, float), np.array(pa, float), atol=1e-12)


def test_add_global_boundaries_is_additive(df_annotations, df_analysis):
    out = add_global_boundaries(df_annotations, df_analysis)
    for col in df_annotations.columns:
        assert out[col].equals(df_annotations[col])
    assert {"t_Q_on_q3", "t_S_off_q3", "t_T_off_t3", "t_P_on_m3", "t_P_peak_m3", "t_P_off_m3"} <= set(out.columns)
    pw = out[["t_P_on_m3", "t_P_peak_m3", "t_P_off_m3", "t_Q_on"]].dropna()
    assert len(pw) / len(out) > 0.5
    assert (pw.t_P_on_m3 < pw.t_P_peak_m3).all() and (pw.t_P_peak_m3 < pw.t_P_off_m3).all() and (pw.t_P_off_m3 < pw.t_Q_on).all()
    assert out.attrs["global_boundaries_vcg"] == ("Xg", "Yg", "Zg")
    ok = out[["t_Q_on_q3", "t_R_peak+", "t_S_off_q3", "t_T_off_t3"]].dropna()
    assert len(ok) / len(out) > 0.7
    assert (ok["t_Q_on_q3"] < ok["t_R_peak+"]).all()
    assert (ok["t_R_peak+"] < ok["t_S_off_q3"]).all()
    assert (ok["t_S_off_q3"] < ok["t_T_off_t3"]).all()


# ── P bestätigt und M3 als P-Grenzen ──────────────────────────────────────

def test_p_similarity_high_for_repeating_p_low_for_random(synthetic):
    from vcgsuite.annotation import p_similarity
    t, V, R = synthetic
    q = qrs_bounds_q3(t, V, R, FS)[:, 0]
    c = p_similarity(t, V, q, FS)
    assert np.nanmin(c) > 0.95
    rng = np.random.default_rng(1)                                   # unregelmäßige Wellen statt P, für jeden Schlag andere
    W = V.copy()
    for r in R:
        i = (t > r - 0.32) & (t < r - 0.06)
        W[i] = sum(rng.normal(0, 0.1, 3) * np.sin(2 * np.pi * f * t[i] + rng.uniform(0, 6.28))[:, None] for f in (5.0, 6.5, 8.0))
    assert np.nanmedian(p_similarity(t, W, q, FS)) < 0.5
    Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    np.testing.assert_allclose(p_similarity(t, V @ Q.T, q, FS), c, atol=0.01)   # Median je Achse: nur annähernd drehinvariant
    assert np.isnan(p_similarity(t, V, q[:3], FS)).all()             # unter vier Schlägen keine Aussage


def test_use_m3_p_wave_replaces_and_keeps_old_values():
    import pandas as pd
    from vcgsuite.annotation import use_m3_p_wave
    df = pd.DataFrame({"t_P_on": [1.0, 2.0, 3.0], "t_P_peak": [1.1, 2.1, 3.1], "t_P_off": [1.2, 2.2, 3.2],
                       "t_P_on_m3": [0.9, np.nan, 2.9], "t_P_peak_m3": [1.0, np.nan, 3.0], "t_P_off_m3": [1.1, np.nan, 3.1],
                       "P_confirmed_m3": [True, False, False]})
    out = use_m3_p_wave(df)
    assert out.t_P_on.tolist()[0] == 0.9 and np.isnan(out.t_P_on[1]) and out.t_P_on[2] == 2.9
    assert out.t_P_on_lib.tolist() == [1.0, 2.0, 3.0] and df.t_P_on.tolist() == [1.0, 2.0, 3.0]
    strict = use_m3_p_wave(out, require_confirmed=True)
    assert np.isnan(strict.t_P_peak[2]) and strict.t_P_peak_lib.tolist() == [1.1, 2.1, 3.1]
    with pytest.raises(ValueError, match="add_global_boundaries"):
        use_m3_p_wave(df[["t_P_on", "t_P_peak", "t_P_off"]])
