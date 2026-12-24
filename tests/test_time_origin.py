"""Dieselben Herzschläge geben dieselben Zahlen, egal wo die Zeitachse beginnt und wie lang die Aufnahme ist (`_timeaxis.EDGE_S`)."""

import numpy as np
import pandas as pd
import pytest

import vcgsuite as ecg
from test_regression import _ludb_csv, _synth_easi_csv
from vcgsuite._timeaxis import median_dt, samples
from vcgsuite.annotation import add_global_boundaries
from vcgsuite.features.loop import geometry_frame, loop_table


@pytest.mark.parametrize("fs", [125, 128, 200, 250, 256, 360, 500, 512, 1000])
def test_samples_do_not_depend_on_length_or_origin(fs):
    dts = {median_dt((np.arange(int(n * fs)) + off * fs) / fs) for off in (0, 600, 40000, 80000) for n in (10, 125, 167, 1800)}
    for ms in (10, 15, 20, 30, 50, 60, 380):
        assert {samples(ms, dt) for dt in dts} == {round(round(ms * fs / 1000, 4))}
        assert {samples(ms, dt, truncate=True) for dt in dts} == {int(round(ms * fs / 1000, 4))}


def test_r_peaks_do_not_depend_on_time_origin():
    """Mindestabstand 400 ms: Zacken in genau 100 Abtastpunkten Abstand (250 Hz) überall gleich behandeln."""
    n = 60 * 250
    a = np.zeros(n)
    a[250::100] = 1.0 + 0.1 * (np.arange(len(a[250::100])) % 2)
    found = [ecg.detect_r_peaks(pd.DataFrame({"Time": (np.arange(n) + off * 250) / 250, "A_abs": a}))[0] - off
             for off in (0, 7, 600, 1740, 40000, 80000)]
    for f in found:
        np.testing.assert_allclose(f, found[0], atol=1e-6)
    assert len(found[0]) == len(a[250::100])


@pytest.fixture(scope="module", params=["easi", "ludb"])
def signal(request, tmp_path_factory):
    d = tmp_path_factory.mktemp("origin")
    if request.param == "easi":
        return ecg.load_and_process(str(_synth_easi_csv(d)), mode="easi", use_zapline=False)
    return ecg.load_and_process(str(_ludb_csv(d)), mode="12ch", fs=500, use_zapline=False)


def _all(df, start):
    """Alle Marken (relativ zu `start`) und Merkmale, Zeitachse ab `start`."""
    fs = df.attrs["fs"]
    df = df.copy()
    df["Time"] = (np.arange(len(df)) + int(start * fs)) / fs
    df, _ = ecg.compute_vcg_kinematics(df)
    r, _ = ecg.detect_r_peaks(df)
    ann = ecg.annotate_all_beats(df, r, ecg.detect_r_turn(df, r)[0])
    rot = ecg.compute_beat_rotation(ann, df)
    tab = loop_table(geometry_frame(df), ann, rot)
    ann = add_global_boundaries(ann, df)
    for f in (ann, tab):
        for c in [c for c in f if c.startswith("t_")]:
            f[c] -= start
    return ann, tab


@pytest.mark.parametrize("start", [1740.0, 40000.0])
def test_results_do_not_depend_on_time_origin(signal, start):
    for a, b in zip(_all(signal, 0.0), _all(signal, start)):
        for c in a.select_dtypes("number"):
            x, y = a[c].to_numpy(float), b[c].to_numpy(float)
            np.testing.assert_array_equal(np.isnan(x), np.isnan(y), err_msg=c)
            np.testing.assert_allclose(y, x, rtol=0, atol=1e-5 * np.nanmax(np.abs(x), initial=1e-6), err_msg=c)
