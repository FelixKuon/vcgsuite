"""vcgsuite.preprocessing.filter — insbesondere den Schalter remove_hum.

Rein synthetisch, benötigt keine echten Aufnahmedaten und läuft daher
immer (auch in CI).
"""

import logging
import sys
from unittest.mock import patch

import numpy as np
import pytest

from vcgsuite.preprocessing import remove_mains, zapline
from vcgsuite.preprocessing.filter import filter_pipeline, filter_pipeline_dual, fir_bandpass


def _make_signals(fs=250.0, n_seconds=10.0, n_channels=2):
    n = int(fs * n_seconds)
    t = np.arange(n) / fs
    rng = np.random.default_rng(0)
    signals = []
    for ch in range(n_channels):
        sig = (
            0.5 * np.sin(2 * np.pi * 1.2 * t)          # "Herzschlag"-artige Komponente
            + 0.1 * np.sin(2 * np.pi * 50.0 * t)         # Netzbrumm
            + 0.02 * rng.standard_normal(n)              # Rauschen
        )
        signals.append(sig)
    return signals, fs


def test_filter_pipeline_keeps_hum_when_disabled():
    signals, fs = _make_signals()

    with patch("vcgsuite.preprocessing.filter.remove_mains") as mock_mains:
        filter_pipeline(signals, fs=fs, remove_hum=False)
        mock_mains.assert_not_called()


def test_filter_pipeline_removes_hum_by_default():
    signals, fs = _make_signals()

    with patch(
        "vcgsuite.preprocessing.filter.remove_mains", wraps=remove_mains
    ) as mock_mains:
        filter_pipeline(signals, fs=fs)
        mock_mains.assert_called_once()


def test_filter_pipeline_output_shape_matches_input_with_and_without_remove_hum():
    signals, fs = _make_signals()

    out_with = filter_pipeline(signals, fs=fs, remove_hum=True)
    out_without = filter_pipeline(signals, fs=fs, remove_hum=False)

    assert len(out_with) == len(signals)
    assert len(out_without) == len(signals)
    for s_in, s_out in zip(signals, out_without):
        assert len(s_out) == len(s_in)


def test_hp_taps_scale_with_fs_and_are_odd():
    from vcgsuite.preprocessing.filter import hp_taps_for
    assert hp_taps_for(250) == 1001
    assert hp_taps_for(500) == 2001
    assert hp_taps_for(100) == 401


def test_default_highpass_is_0p5_hz_and_removes_dc_at_500_hz():
    # Regression: der alte Standard (1.5 Hz, 201 Taps) daempfte bei 500 Hz den Gleichanteil nur auf 0.17 der Leistung.
    from vcgsuite.preprocessing.filter import fir_bandpass
    fs = 500.0
    n = int(fs * 10)                      # 10 s: kuerzer als 3*Taps, filtfilt braucht padlen < n
    t = np.arange(n) / fs
    sig = 1.0 + 0.5 * np.sin(2 * np.pi * 5.0 * t)
    out = fir_bandpass([sig], fs=fs)[0]
    assert out.shape == sig.shape
    mid = slice(int(2 * fs), int(8 * fs))
    assert abs(out[mid].mean()) < 0.05    # Gleichanteil weg
    assert out[mid].std() > 0.3           # 5-Hz-Anteil bleibt (Amplitude 0.5 -> std 0.35)


def test_legacy_highpass_still_reproducible():
    from vcgsuite.preprocessing.filter import fir_bandpass
    signals, fs = _make_signals(fs=250.0)
    new = fir_bandpass(signals, fs=fs)
    old = fir_bandpass(signals, fs=fs, hp_cutoff=1.5, hp_taps=201)
    assert not np.allclose(new[0], old[0])


def test_filter_pipeline_dual_annotation_is_legacy_and_geometry_is_default():
    from vcgsuite.preprocessing.filter import filter_pipeline_dual, fir_bandpass
    signals, fs = _make_signals(fs=250.0)
    ann, geo = filter_pipeline_dual(signals, fs=fs, remove_hum=False)
    assert np.allclose(ann[0], fir_bandpass(signals, fs=fs, hp_cutoff=1.5, hp_taps=201)[0])
    assert np.allclose(geo[0], fir_bandpass(signals, fs=fs)[0])


def test_fir_filtfilt_matches_scipy_filtfilt():
    from scipy.signal import filtfilt, firwin
    from vcgsuite.preprocessing.filter import _fir_filtfilt
    rng = np.random.default_rng(0)
    x = np.cumsum(rng.standard_normal(5000)) * 0.01 + np.sin(np.linspace(0, 60, 5000)) + 1.0
    for taps, fc, kind in ((201, 1.5, False), (2001, 0.5, False), (21, 37.5, True)):
        b = firwin(taps, fc, pass_zero=kind, fs=500.0)
        pl = min(3 * taps, len(x) - 1)
        assert np.allclose(_fir_filtfilt(b, x, pl), filtfilt(b, [1], x, padlen=pl), atol=1e-9, rtol=0)


def test_fir_bandpass_logs_instead_of_printing(capsys, caplog):
    # Seit 0.3.0: kein Text auf stdout (Windows-Konsolen mit cp1252 scheiterten an "→"), Meldung über logging.
    from vcgsuite.preprocessing.filter import fir_bandpass
    signals, fs = _make_signals(fs=130.0)
    with caplog.at_level(logging.INFO, logger="vcgsuite"):
        fir_bandpass(signals, fs=fs, hp_cutoff=1.5, hp_taps=201, lp_cutoff=37.5, lp_taps=21)
    assert capsys.readouterr().out == ""
    assert any("FIR: HP 1.5 Hz (201 Taps)" in r.getMessage() for r in caplog.records)


def test_mains_hum_is_gone_before_the_bandpass():
    signals, fs = _make_signals()
    hum = np.sin(2 * np.pi * 50.0 * np.arange(len(signals[0])) / fs)
    left = [abs(np.dot(fir_bandpass(remove_mains(signals, fs), fs=fs, lp_cutoff=100, lp_taps=5)[0], hum)),
            abs(np.dot(fir_bandpass(signals, fs=fs, lp_cutoff=100, lp_taps=5)[0], hum))]
    assert left[0] < 0.02 * left[1]


def test_zapline_on_request_without_meegkit():
    signals, fs = _make_signals(n_channels=3)
    with patch.dict(sys.modules, {"meegkit": None}):                                     # simuliert: nicht installiert
        out = filter_pipeline(signals, fs=fs, remove_hum="zapline")
        ann, geo = filter_pipeline_dual(signals, fs=fs, remove_hum="zapline")
    want = fir_bandpass(zapline(signals, fs=fs), fs=fs)
    for a, b, c in zip(out, geo, want):
        assert np.array_equal(a, c) and np.array_equal(b, c)
    assert not np.allclose(out[0], filter_pipeline(signals, fs=fs)[0], atol=1e-6)
    with pytest.raises(ValueError, match="remove_hum"):
        filter_pipeline(signals, fs=fs, remove_hum="notch")


def test_old_zapline_arguments_are_refused():
    """`use_zapline`/`nremove_zap` gibt es seit 0.5.0 nicht mehr: klarer Fehler statt stillschweigend andere Zahlen."""
    signals, fs = _make_signals()
    with pytest.raises(TypeError, match="use_zapline"):
        filter_pipeline(signals, fs=fs, use_zapline=False)
