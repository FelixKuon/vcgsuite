"""Stapelrechnung = Einzelrechnung: schnelle Fassungen gegen die einfachen, bis aufs Bit."""

import numpy as np
import pandas as pd
import pytest

from vcgsuite._flattest import flattest_starts
from vcgsuite._timeaxis import EDGE_S, nearest_index
from vcgsuite.annotation import annotate_all_beats, annotate_beat_hierarchical, detect_consensus
from vcgsuite.annotation.annotate import ALL_MARKERS
from vcgsuite.annotation.batch import Signals, consensus_batch
from vcgsuite.annotation.global_boundaries import _median_of_others
from vcgsuite.features.loop.baseline import baseline_d_window, baseline_d_windows, previous_t_off
from vcgsuite.kinematics.constants import HIERARCHICAL_STRATEGIES, HIERARCHICAL_WINDOWS


@pytest.mark.parametrize("with_turn", [True, False])
def test_annotate_all_beats_equals_single_beats(df_kinematics, r_peaks, r_turn, with_turn):
    rp, rt = r_peaks[0], r_turn[0] if with_turn else np.full(len(r_peaks[0]), np.nan)
    df = annotate_all_beats(df_kinematics, rp, rt)
    for i, (p, u) in enumerate(zip(rp, rt)):
        one = annotate_beat_hierarchical(df_kinematics, p, r_turn_t=u)
        np.testing.assert_array_equal([df.loc[i, f"t_{m}"] for m in ALL_MARKERS], [one[m] for m in ALL_MARKERS])


@pytest.mark.parametrize("marker", list(HIERARCHICAL_WINDOWS))
def test_consensus_batch_equals_detect_consensus(df_kinematics, r_peaks, marker):
    # Anker auch am Rand, außerhalb und NaN; die Fenster dort sind kürzer, leer oder ungültig
    t = df_kinematics["Time"].to_numpy()
    anchors = np.concatenate([r_peaks[0] + 0.0013, [t[0], t[0] + 0.03, t[-1] - 0.02, t[-1] + 5, np.nan]])
    w, st = HIERARCHICAL_WINDOWS[marker], HIERARCHICAL_STRATEGIES[marker]
    got = consensus_batch(Signals(df_kinematics), anchors, w["lo_ms"], w["hi_ms"], st)
    want = [detect_consensus(df_kinematics, a, w["lo_ms"], w["hi_ms"], st)[0] if np.isfinite(a) else np.nan for a in anchors]
    np.testing.assert_array_equal(got, want)


def test_constant_signal_gives_no_vote():
    t = np.arange(200) / 250.0
    df = pd.DataFrame({"Time": t, "X": 1.0, "Y": 0.0, "Z": 0.0, "Curvature": 0.0, "A_abs": 0.0, "V_abs": 0.0, "Torsion": 0.0})
    assert np.isnan(consensus_batch(Signals(df), np.array([0.4]), -50, 50, [("r_raw", "MAX"), ("dA_abs_dt", "MIN")])).all()


def test_baseline_windows_equal_single(df_kinematics, df_annotations):
    q, prev = df_annotations["t_Q_on"].to_numpy(float), previous_t_off(df_annotations)
    got = baseline_d_windows(df_kinematics, q, prev)
    assert got == [baseline_d_window(df_kinematics, a, b) for a, b in zip(q, prev)]
    assert any(w is not None for w in got)


def test_flattest_starts_equals_loop():
    rng = np.random.default_rng(0)
    t, V = np.arange(1000) / 250.0, np.cumsum(rng.normal(size=(1000, 3)), axis=0)
    starts = [np.arange(a, a + d, 0.005) for a, d in zip(rng.uniform(0, 3.9, 40), rng.uniform(0, 0.3, 40))] + [np.empty(0), np.array([9.0])]
    want = []
    for s in starts:
        best, bs = np.inf, np.nan
        for s0 in s:
            i0, i1 = np.searchsorted(t, s0), np.searchsorted(t, s0 + 0.035)
            if i1 - i0 >= 3:
                length = np.linalg.norm(np.diff(V[i0:i1], axis=0), axis=1).sum()
                if length < best:
                    best, bs = length, s0
        want.append(bs)
    np.testing.assert_array_equal(flattest_starts(t, V, starts, 0.035), want)


@pytest.mark.parametrize("n", [4, 5, 11, 12])
def test_median_of_others_equals_delete(n):
    S = np.random.default_rng(n).integers(0, 6, size=(n, 20, 3)).astype(float)          # viele Gleichstände
    want = np.array([np.median(np.delete(S, j, axis=0), axis=0) for j in range(n)])
    np.testing.assert_array_equal(_median_of_others(S), want)


def test_nearest_index_equals_first_within_tolerance():
    t = np.sort(np.random.default_rng(1).integers(0, 50, 300)) / 7.0                     # mit doppelten Zeiten
    for x in np.concatenate([t[::7], np.linspace(-1, 9, 400), (t[1:] + t[:-1])[::5] / 2]):
        d = np.abs(t - x)
        assert nearest_index(x, t) == int(np.flatnonzero(d <= d.min() + EDGE_S)[0])
