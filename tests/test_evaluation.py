"""Auswerte-Werkzeug fuer Mehrableitungs-Referenzen (vcgsuite.evaluation)."""

import numpy as np

from vcgsuite.evaluation import evaluate_record, fit_trivial_offsets, global_reference, summarize, trivial_detector

FS = 500.0


def _gt(shift_by_lead):
    """Drei Ableitungen, Schlaege alle 500 Abtastpunkte ab 1000; QRS_on je Ableitung verschoben, nur Schlaege 1..6 annotiert."""
    R = 1000 + 500 * np.arange(8)
    gt = {}
    for ld, s in shift_by_lead.items():
        gt[ld] = {w: [] for w in ("P_on", "P_peak", "P_off", "QRS_on", "R_peak", "QRS_off", "T_on", "T_peak", "T_off")}
        gt[ld]["R_peak"] = list(R[1:7]); gt[ld]["QRS_on"] = list(R[1:7] - 20 + s)
    return gt, R


def test_perfect_and_edges():
    gt, R = _gt({"a": 0, "b": 0, "c": 0})
    det = {"QRS_on": R - 20, "R_peak": R}                         # findet auch die 2 unannotierten Randschlaege
    full = summarize({1: evaluate_record(det, gt, FS, restrict_to_annotated=False)}).set_index("wave")
    rng = summarize({1: evaluate_record(det, gt, FS)}).set_index("wave")
    assert rng.loc["QRS_on", "F1"] == 100 and full.loc["QRS_on", "F1"] < 100
    assert rng.loc["QRS_on", "PL_m"] == 0 and rng.loc["QRS_on", "GL_m"] == 0


def test_global_reference_integer_delta():
    tv = np.array([100, 105, 110, 140])
    assert global_reference(tv, "QRS_on", n=2, delta=5) == 105    # 100 hat nur einen Nachbarn mit <= 5, 105 hat zwei (genau 5 zaehlt)
    assert global_reference(tv, "QRS_on", n=1, delta=5) == 100
    assert global_reference(tv, "T_peak") == np.median(tv)


def test_trivial_detector_and_nearest_lead_masks_spread():
    gt, R = _gt({"a": -10, "b": 0, "c": 10})
    off = fit_trivial_offsets({1: gt}, {1: R}, FS)
    det = trivial_detector(R, {"QRS_on": off["QRS_on"]})
    s = summarize({1: evaluate_record(det, gt, FS)}).set_index("wave")
    assert s.loc["QRS_on", "F1"] == 100                           # Toleranz verschluckt die Streuung der Referenz
    assert abs(s.loc["QRS_on", "NL_m"]) < 1e-9 and s.loc["QRS_on", "PL_sd_all"] > 15
