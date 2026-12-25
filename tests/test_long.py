"""Blockweise Auswertung (`vcgsuite.long`) gegen die Rechnung am Stück."""

import numpy as np
import pandas as pd
import pytest

import vcgsuite as ecg
from test_regression import _ludb_csv, _synth_easi_csv
from vcgsuite.annotation import add_global_boundaries
from vcgsuite.features.loop import geometry_frame, loop_table
from vcgsuite.long import LongRecording

BLOCK = dict(block_s=100.0, margin_s=25.0)


@pytest.fixture(scope="module")
def easi(tmp_path_factory):
    return _synth_easi_csv(tmp_path_factory.mktemp("long"), dur=1000.0 / 6)       # zwei Blöcke zu je 100 s, Rest 67 s


@pytest.fixture(scope="module")
def whole(easi):
    """Dieselbe Kette am Stück."""
    df, _ = ecg.compute_vcg_kinematics(ecg.load_and_process(str(easi), mode="easi"))
    r, _ = ecg.detect_r_peaks(df)
    ann = ecg.annotate_all_beats(df, r, ecg.detect_r_turn(df, r)[0])
    rot = ecg.compute_beat_rotation(ann, df)
    return df, add_global_boundaries(ann, df), rot, loop_table(geometry_frame(df), ann, rot)


@pytest.fixture(scope="module")
def rec(easi, monkeypatch_module):
    monkeypatch_module.setattr("vcgsuite.long.MIN_TAIL_S", 30.0)
    monkeypatch_module.setattr("vcgsuite.long.CHUNK_ROWS", 7001)                  # Stücke, die nicht zu den Blöcken passen
    return LongRecording.from_file(easi, "easi", 250, **BLOCK)


@pytest.fixture(scope="module")
def monkeypatch_module():
    with pytest.MonkeyPatch.context() as m:
        yield m


def _same(a: pd.DataFrame, b: pd.DataFrame, skip=(), rtol=1e-4):
    assert len(a) == len(b)
    for c in b.select_dtypes("number").columns.difference(list(skip)):
        x, y = a[c].to_numpy(float), b[c].to_numpy(float)
        np.testing.assert_array_equal(np.isnan(x), np.isnan(y), err_msg=c)
        atol = 1e-6 if c.startswith("t_") else rtol * np.nanmax(np.abs(y), initial=1e-9)
        np.testing.assert_allclose(x, y, rtol=0, atol=atol, err_msg=c)


@pytest.mark.parametrize("workers", [1, 2])
def test_blocks_equal_whole_recording(rec, whole, workers):
    seen = []
    res = rec.analyze(workers=workers, progress=seen.append)
    assert rec.n_blocks == 2 and seen == [0.5, 1.0] and res.skipped == []
    _same(res.annotations, whole[1], skip=["P_sim_m3"])                           # Vergleich mit den Schlägen des Blocks
    _same(res.rotation, whole[2])
    _same(res.table, whole[3])


def test_fast_rhythm_across_block_boundary(tmp_path, monkeypatch):
    """190/min von 80 bis 120 s, die Blockgrenze (100 s) liegt mittendrin: dieselben Schläge wie am Stück, keiner fehlt oder doppelt."""
    monkeypatch.setattr("vcgsuite.long.MIN_TAIL_S", 30.0)
    rr = np.r_[np.full(94, 0.85), np.full(127, 60 / 190), np.full(56, 0.85)]
    path = _synth_easi_csv(tmp_path, dur=1000.0 / 6, rr=rr)
    df, _ = ecg.compute_vcg_kinematics(ecg.load_and_process(str(path), mode="easi"))
    r, _ = ecg.detect_r_peaks(df)
    rec = LongRecording.from_file(path, "easi", 250, **BLOCK)
    res = rec.analyze(boundaries=False)
    t = res.annotations["t_R_peak+"].to_numpy()
    assert rec.n_blocks == 2 and len(res.table) == len(t)
    np.testing.assert_allclose(t, r, atol=1e-6)
    want = np.cumsum(rr)
    assert len(t) == (want < 1000.0 / 6 - 1).sum()
    np.testing.assert_allclose(t, want[:len(t)], atol=0.03)


def test_beats_exactly_200_ms_apart_are_kept(monkeypatch):
    """Der kleinste Abstand von `detect_r_peaks` gilt nicht als doppelt gezählter Schlag."""
    rng = np.random.default_rng(0)
    r = np.arange(2, 28, 0.2)
    monkeypatch.setattr("vcgsuite.long.detect_r_peaks", lambda df: (r, r))
    res = LongRecording(rng.standard_normal((30 * 250, 3)), "easi", 250).analyze(features=False, boundaries=False)
    assert len(res.annotations) == len(r)


def test_window_equals_whole_signal(rec, whole):
    for t0, t1 in ((0, 3), (95, 105), (160, 400)):                                # Anfang, über die Blockgrenze, Ende
        w = rec.window(t0, t1)
        df = whole[0][(whole[0]["Time"] >= t0 - 1e-9) & (whole[0]["Time"] <= t1 + 1e-9)].reset_index(drop=True)
        w = w[w["Time"] <= t1 + 1e-9]                                              # am Rand höchstens ein Punkt mehr
        np.testing.assert_allclose(w["Time"], df["Time"], atol=1e-9)
        for c in ("X", "Yg", "A_abs", "V_IS"):
            np.testing.assert_allclose(w[c], df[c], atol=1e-5 * df[c].abs().max(), err_msg=c)
    assert rec.window(0, 3).attrs["fs"] == 250
    with pytest.raises(ValueError, match="außerhalb"):
        rec.window(1000, 1010)


def test_per_block_and_skipped_blocks(easi):
    x = pd.read_csv(easi, sep=";").to_numpy(float)
    x[:, 1][30:40] = np.nan                                                       # Lücke
    x = np.vstack([x, np.zeros((100 * 250, 3)), x])                               # Elektroden ab
    rec = LongRecording(x, "easi", 250, **BLOCK)
    res = rec.analyze(features=False, boundaries=False, per_block=lambda df, ann, rot, tab: pd.DataFrame({"n": np.full(len(ann), len(ann))}))
    assert rec.n_filled == 20 and res.table is None and len(res.extra) == len(res.annotations)
    t = res.annotations["t_R_peak+"].to_numpy()
    assert (np.diff(t) > 0.3).all() and not ((t > 168) & (t < 265)).any()
    assert res.annotations["beat_id"].tolist() == list(range(len(t)))


def test_constant_signal_and_bad_arguments():
    with pytest.raises(ValueError, match="Keine Herzschläge"):
        LongRecording(np.zeros((250 * 60, 3)), "easi", 250).analyze()
    with pytest.raises(ValueError):
        LongRecording(np.zeros((10, 3)), "1ch")
    with pytest.raises(ValueError):
        LongRecording(np.zeros((10, 3)), "easi", block_s=60)


def test_12_leads(tmp_path):
    path = _ludb_csv(tmp_path)
    rec = LongRecording.from_file(path, "12ch", 500)
    df = ecg.load_and_process(str(path), mode="12ch", fs=500)
    np.testing.assert_allclose(rec.window(2, 4)["Xg"], df["Xg"][1000:2001], atol=1e-6)
    assert len(rec.analyze().table) == len(rec.analyze(features=False).annotations) > 5
