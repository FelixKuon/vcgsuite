"""Netzbrummen: eigene ZapLine gegen meegkit, `remove_mains` gegen bekannte Wahrheit (alles synthetisch)."""

import contextlib
import io

import numpy as np
import pytest

from vcgsuite.preprocessing.filter import fir_bandpass
from vcgsuite.preprocessing.mains import mains_margin, remove_mains, zapline_dss


def _ecg(fs, dur, n_ch, seed=0, noise=0.005):
    """Zacken (QRS), T-Wellen und Rauschen in mV, je Kanal andere Gewichte. -> (Signal, Maske QRS)"""
    rng = np.random.default_rng(seed)
    t = np.arange(int(fs * dur)) / fs
    beats = np.cumsum(0.8 + 0.05 * rng.standard_normal(int(dur / 0.6)))
    x = np.zeros((len(t), n_ch))
    qrs = np.zeros(len(t), bool)
    waves = [(off, w, a * rng.standard_normal(n_ch)) for off, w, a in
             ((-0.02, 0.008, 0.4), (0.0, 0.01, 1.0), (0.02, 0.008, 0.5), (0.27, 0.045, 0.3))]
    for b in beats[beats < dur]:
        for off, w, a in waves:
            x += np.exp(-0.5 * ((t - b - off) / w) ** 2)[:, None] * a
        qrs |= np.abs(t - b) < 0.05
    return x + noise * rng.standard_normal(x.shape) + 0.7, qrs


def _hum(fs, n, n_ch, f=50.0, amp=0.2, seed=1):
    """`amp` mV, je Kanal andere Stärke und Phase."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)[:, None] / fs
    return amp * rng.uniform(0.4, 1, n_ch) * np.sin(2 * np.pi * f * t + rng.uniform(0, 6, n_ch))


def _clean(x, fs, fline=50.0):
    return np.column_stack(remove_mains(list(x.T), fs, fline))


def _filt(x, fs):
    return np.column_stack(fir_bandpass(list(x.T), fs=fs))


def _rms_uv(e):
    return 1000 * np.sqrt((e ** 2).mean())


@pytest.mark.parametrize("fs,fline,n_ch,nremove,n", [(250, 50, 3, 1, 5000), (250, 60, 3, 1, 5001), (500, 50, 8, 1, 5000),
                                                     (500, 60, 8, 2, 4999), (1000, 50, 5, 3, 12000), (360, 60, 2, 1, 7200)])
def test_zapline_equals_meegkit(fs, fline, n_ch, nremove, n):
    dss = pytest.importorskip("meegkit.dss", reason="Referenz für ZapLine")
    x = _ecg(fs, n / fs + 1, n_ch)[0][:n] + _hum(fs, n, n_ch, fline)
    with contextlib.redirect_stdout(io.StringIO()):
        want = dss.dss_line(x.copy(), fline, fs, nremove=nremove, nfft=4 * fs)[0]
    np.testing.assert_allclose(zapline_dss(x, fs, fline, nremove), want, rtol=0, atol=1e-10 * x.std())


def test_zapline_dependent_channels():
    """Zwölf Kanäle haben nur Rang 8: die abhängigen dürfen nichts verändern."""
    dss = pytest.importorskip("meegkit.dss", reason="Referenz für ZapLine")
    x = _ecg(500, 10, 2)[0] + _hum(500, 5000, 2)
    x = np.column_stack([x, x[:, 1] - x[:, 0], -(x[:, 0] + x[:, 1]) / 2])
    with contextlib.redirect_stdout(io.StringIO()):
        want = dss.dss_line(x.copy(), 50, 500, nremove=1, nfft=2000)[0]
    np.testing.assert_allclose(zapline_dss(x, 500), want, rtol=0, atol=1e-9 * x.std())


def test_zapline_flat_and_nan():
    assert np.all(zapline_dss(np.ones((1000, 3)), 250) == 0)
    with pytest.raises(ValueError, match="NaN"):
        zapline_dss(np.full((1000, 3), np.nan), 250)


@pytest.mark.parametrize("fs", [250, 500])
@pytest.mark.parametrize("n_ch", [1, 3, 8])
def test_remove_mains_leaves_clean_ecg_alone(fs, n_ch):
    x, qrs = _ecg(fs, 30, n_ch)
    e = _filt(_clean(x, fs), fs) - _filt(x, fs)
    assert _rms_uv(e[qrs]) < 1 and _rms_uv(e[~qrs]) < 1 and 1000 * np.abs(e).max() < 5


@pytest.mark.parametrize("fs,fline,f", [(250, 50, 50), (500, 50, 50), (500, 50, 49.9), (250, 50, 50.1), (250, 60, 60), (500, 60, 60),
                                        (360, 50, 50), (130, 50, 50)])
def test_remove_mains_removes_strong_hum(fs, fline, f):
    x, qrs = _ecg(fs, 30, 3)
    y = _clean(x + _hum(fs, len(x), 3, f), fs, fline)
    e = _filt(y, fs) - _filt(x, fs)
    assert _rms_uv(e[qrs]) < 2 and _rms_uv(e[~qrs]) < 2
    mid = slice(2 * fs, -2 * fs)
    assert _rms_uv((y - x)[mid]) < 0.05 * _rms_uv(_hum(fs, len(x), 3, f)[mid])     # auch ohne Tiefpass


@pytest.mark.parametrize("seed,shift", [(0, 5), (1, -15), (1, -10), (2, -5), (2, 5)])
def test_remove_mains_cut_inside_qrs(seed, shift):
    """Aufnahme beginnt und endet mitten im QRS: die aufgefüllten Randwerte dürfen nicht mitgeschätzt werden (sonst 7 bis 8 µV)."""
    fs = 500
    x, qrs = _ecg(fs, 20, 3, seed)
    centre = np.where(np.diff(qrs.astype(int)) == 1)[0] + 25
    y = x[centre[2] + shift:centre[-3] + shift]
    assert 1000 * np.abs(_clean(y, fs) - y).max() < 6.2


def test_remove_mains_harmonics_and_mean():
    fs = 500
    x, _ = _ecg(fs, 20, 3)
    y = _clean(x + _hum(fs, len(x), 3) + _hum(fs, len(x), 3, 150, 0.1, 2) + _hum(fs, len(x), 3, 100, 0.05, 3), fs)
    assert _rms_uv((y - x)[2 * fs:-2 * fs]) < 5
    np.testing.assert_allclose(y.mean(axis=0), x.mean(axis=0), atol=1e-3)


@pytest.mark.parametrize("fs,fline", [(250, 50.0), (500, 60.0)])
def test_remove_mains_blocks_equal_whole(fs, fline, monkeypatch):
    import vcgsuite.preprocessing.mains as mains
    x = _ecg(fs, 100, 3)[0] + _hum(fs, 100 * fs, 3, fline)
    monkeypatch.setattr(mains, "BLOCK_S", 1e9)
    whole = _clean(x, fs, fline)
    m, cut = mains_margin(fs), 47 * fs + 13                                         # von Hand geteilt, Schnitt an krummer Stelle
    a, b = _clean(x[:cut + m], fs, fline)[:cut], _clean(x[cut - m:], fs, fline)[m:]
    np.testing.assert_allclose(np.vstack([a, b]), whole, rtol=0, atol=1e-9)
    monkeypatch.setattr(mains, "BLOCK_S", 17.3)                                     # eigene Stückelung
    np.testing.assert_allclose(_clean(x, fs, fline), whole, rtol=0, atol=1e-9)


def test_remove_mains_nan_stay_local():
    fs = 250
    x = _ecg(fs, 40, 3)[0] + _hum(fs, 40 * fs, 3)
    holes = x.copy()
    holes[2000:2300, 1] = np.nan
    y, want = _clean(holes, fs), _clean(x, fs)
    np.testing.assert_array_equal(np.isnan(y), np.isnan(holes))
    far = np.r_[0:1700, 2600:len(x)]
    assert 1000 * np.abs(y[far] - want[far]).max() < 2


def test_remove_mains_scale_input_and_edge_cases():
    fs = 250
    x = _ecg(fs, 20, 3)[0] + _hum(fs, 20 * fs, 3)
    before = x.copy()
    y = _clean(x, fs)
    np.testing.assert_array_equal(x, before)
    np.testing.assert_allclose(_clean(x * 1e-3, fs) * 1e3, y, atol=1e-9)              # Einheit egal (mV, V, µV)
    np.testing.assert_allclose(_clean(x * 1e3, fs) * 1e-3, y, atol=1e-9)
    np.testing.assert_allclose(_clean(np.full((5000, 2), 3.0), fs), 3.0, atol=1e-12)  # abgefallene Elektrode
    np.testing.assert_array_equal(_clean(x[:5], fs), x[:5])                           # zu kurz
    np.testing.assert_array_equal(_clean(x, 100), x)                                  # Netzfrequenz ab Nyquist
    assert remove_mains([], fs) == []


@pytest.mark.parametrize("fs", [250, 500])
def test_flat_line_stays_flat(fs):
    """Elektrode ab: in der Nulllinie wird nichts abgezogen, daneben stimmt das Ergebnis, die R-Zacken-Suche findet dort nichts."""
    x, _ = _ecg(fs, 60, 3)
    hum = _hum(fs, len(x), 3)
    a, b = 20 * fs, 40 * fs
    x[a:b] = hum[a:b] = 0
    y = _clean(x + hum, fs)
    assert np.array_equal(y[a:b], x[a:b])
    live = np.r_[2 * fs:a - fs, b + fs:len(x) - 2 * fs]
    assert _rms_uv((_filt(y, fs) - _filt(x, fs))[live]) < 2.0
    edge = np.r_[a - fs // 5:a, b:b + fs // 5]
    assert _rms_uv((y - x)[edge]) < 0.25 * _rms_uv(hum[edge])


def test_one_flat_channel_does_not_stop_the_others():
    x, _ = _ecg(250, 40, 3)
    hum = _hum(250, len(x), 3)
    x[2500:7500, 0] = 0.3
    hum[2500:7500, 0] = 0
    y = _clean(x + hum, 250)
    assert np.all(y[2500:7500, 0] == 0.3)
    assert _rms_uv((_filt(y, 250) - _filt(x, 250))[1000:-1000, 1:]) < 2.0
