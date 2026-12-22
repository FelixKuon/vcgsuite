"""Regressionstest: Zahlen der Verarbeitungskette gegen gespeicherte Referenzwerte (`tests/data/regression_reference.json`).

Eingaben liegen im Repo bzw. werden erzeugt, der Test läuft daher immer (auch in CI):
- LUDB-Record 157 (`examples/data/ludb_record_157`, 12 Kanäle, 500 Hz, 10 s), ohne ZapLine (braucht kein meegkit);
- synthetisches EASI (250 Hz, 60 s, Netzbrumm, Grundlinienschwankung, Rauschen aus `np.random.RandomState`, dessen Folge
  numpy nicht mehr ändert), mit ZapLine (übersprungen ohne meegkit);
- `fir_bandpass` mit den Parametern der Studien-App (130 Hz, 1.5 Hz/201 Taps, 37.5 Hz/21 Taps), Baevsky-SI, HRV.

Verglichen werden je Spalte Anzahl nicht-endlicher Werte, Mittel, Standardabweichung, Minimum und Maximum, für
R-Zacken und Annotationszeiten die Einzelwerte. Toleranz: 1e-6 × größter Betrag der Spalte (Rundungsunterschiede
zwischen numpy-/scipy-Versionen und Plattformen liegen weit darunter; jede echte Änderung der Kette darüber).

Referenz erzeugt mit vcgsuite 0.5.0 (numpy 1.26, pandas 2.2, scipy 1.13); bis 0.4.0 galt die Referenz aus 0.2.0 mit den
alten Matrix-Vorzeichen. Neu schreiben nur bei einer gewollten,
im CHANGELOG begründeten Änderung der Zahlen:  python tests/test_regression.py --write
"""

from __future__ import annotations

import contextlib
import io
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
LUDB_DIR = REPO / "examples" / "data" / "ludb_record_157"
REFERENCE = Path(__file__).resolve().parent / "data" / "regression_reference.json"
RTOL_SCALE = 1e-6
ATOL = 1e-12


# ── Eingaben ────────────────────────────────────────────────────────────────

def _ludb_csv(folder: Path) -> Path:
    hea = (LUDB_DIR / "157.hea").read_text().splitlines()
    n_sig = int(hea[0].split()[1])
    raw = np.fromfile(LUDB_DIR / "157.dat", dtype="<i2").reshape(-1, n_sig).astype(float)
    cols = {}
    for k, line in enumerate(hea[1:1 + n_sig]):
        f = line.split()
        spec = f[2].split("/")[0]                                   # "gain(baseline)"
        gain = float(spec.split("(")[0])
        base = float(spec.split("(")[1].rstrip(")")) if "(" in spec else 0.0
        cols[f[-1].upper()] = (raw[:, k] - base) / gain
    path = folder / "ludb157.csv"
    pd.DataFrame(cols).to_csv(path, sep=";", index=False)
    return path


def _synth_easi_csv(folder: Path, fs: int = 250, dur: float = 60.0) -> Path:
    from vcgsuite.transform.easi2frank import W, T
    rs = np.random.RandomState(20261209)
    t = np.arange(int(fs * dur)) / fs
    rr = 0.85 + 0.05 * np.sin(2 * np.pi * 0.25 * np.arange(200)) + 0.01 * rs.standard_normal(200)
    beats = np.cumsum(rr)
    beats = beats[beats < dur - 1]
    xyz = np.zeros((3, len(t)))
    # (Versatz s, Breite s, Richtung, Amplitude mV) für P, Q, R, S, T
    waves = [(-0.16, 0.025, (0.4, 0.6, 0.2), 0.15), (-0.03, 0.008, (-0.3, 0.2, 0.6), 0.2),
             (0.0, 0.012, (0.7, 0.6, -0.3), 1.4), (0.03, 0.01, (-0.5, -0.6, 0.5), 0.4),
             (0.28, 0.05, (0.6, 0.4, -0.2), 0.35)]
    for tb in beats:
        resp = 1.0 + 0.08 * np.sin(2 * np.pi * 0.25 * tb)
        for off, w, d, a in waves:
            d = np.asarray(d) / np.linalg.norm(d)
            xyz += np.outer(d, a * resp * np.exp(-0.5 * ((t - tb - off) / w) ** 2))
    ai, ei, si = np.linalg.solve(T @ W, xyz)
    v_is = -si
    v_es = ei + v_is
    v_as = ai + v_is
    hum = 0.05 * np.sin(2 * np.pi * 50 * t) + 0.01 * np.sin(2 * np.pi * 150 * t + 0.3)
    wander = 0.3 * np.sin(2 * np.pi * 0.2 * t)
    sig = {name: s + h * hum + h * wander + 0.01 * rs.standard_normal(len(t))
           for name, s, h in (("R", v_is, 1.0), ("M", v_es, 0.8), ("L", v_as, 1.2))}
    path = folder / "synth_easi.csv"
    pd.DataFrame(sig).to_csv(path, sep=";", index=False, float_format="%.12g")
    return path


# ── Kette und Zusammenfassung ───────────────────────────────────────────────

def _table(df: pd.DataFrame) -> dict:
    out = {}
    for c in df.select_dtypes(include=["number", "bool"]).columns:
        a = df[c].to_numpy(dtype=float)
        fin = a[np.isfinite(a)]
        out[str(c)] = [int(len(a) - len(fin))] + ([float(fin.mean()), float(fin.std()), float(fin.min()), float(fin.max())]
                                                  if len(fin) else [])
    return out


def _values(a) -> list:
    return [float(x) if np.isfinite(x) else None for x in np.asarray(a, dtype=float)]


def _chain(df: pd.DataFrame, edr: bool) -> dict:
    import vcgsuite as ecg
    from vcgsuite.annotation import add_global_boundaries
    from vcgsuite.features.loop import (compute_p_wave_features, build_vagus_features, compute_t_wave_features,
                                        compute_qrs_features, merge_loop_features, compute_cycle_features,
                                        geometry_frame, compute_vcg_morph_features, compute_vcg_dir_features)
    from vcgsuite.hrv import (build_rr_dataframe, compute_hrv_full, extract_edr_signal, compute_rsa_hf_power,
                              compute_rsa_amplitude)

    res = {"signal": _table(df)}
    dfk, _ = ecg.compute_vcg_kinematics(df.copy())
    dfk.attrs["fs"] = df.attrs["fs"]
    res["kinematics"] = _table(dfk.drop(columns=df.columns))
    rp, _ = ecg.detect_r_peaks(dfk)
    rt, _ = ecg.detect_r_turn(dfk, rp)
    res["r_peaks"] = _values(rp)
    res["r_turn"] = _values(rt)
    ann = ecg.annotate_all_beats(dfk, rp, rt)
    glob = add_global_boundaries(ann, dfk)
    res["annotation"] = {c: _values(glob[c]) for c in glob.columns if c.startswith("t_")}
    df_r = ecg.compute_beat_rotation(ann, dfk)
    res["rotation"] = _table(df_r)
    geo = geometry_frame(dfk)
    df_p = compute_p_wave_features(geo, ann, df_r)
    df_v = build_vagus_features(geo, ann)
    df_q = compute_qrs_features(geo, ann, df_v, df_p, df_r)
    df_t = compute_t_wave_features(geo, ann, df_r, df_p, df_vagus=df_v)
    res["loop_features"] = _table(merge_loop_features(df_p, df_q, df_t, df_r))
    res["cycle_D"] = _table(compute_cycle_features(geo, ann, df_r, df_q, df_t, df_p=df_p, baseline="D"))
    res["vcg_morph"] = _table(compute_vcg_morph_features(geo, ann))
    res["vcg_dir"] = _table(compute_vcg_dir_features(geo, ann))
    df_rr = build_rr_dataframe(df_r)
    hrv = compute_hrv_full(df_rr["RR_interval"].to_numpy())
    res["hrv"] = {k: [float(v)] for k, v in hrv.items() if np.isscalar(v)}
    if edr:
        _, sig, f_resp, _, _ = extract_edr_signal(df_rr)
        res["edr"] = {"f_resp": [f_resp], "edr": _table(pd.DataFrame({"edr": sig}))["edr"],
                      "rsa_amp": [compute_rsa_amplitude(df_rr, f_resp)], "rsa_hf": [compute_rsa_hf_power(df_rr, f_resp)]}
    return res


def compute_results(cases=("ludb157_idt", "synth_easi_zapline", "app")) -> dict:
    import vcgsuite as ecg
    from vcgsuite.preprocessing.filter import fir_bandpass
    from vcgsuite.hrv import compute_baevsky_stress_index, compute_hrv_full

    out = {}
    with tempfile.TemporaryDirectory() as td, contextlib.redirect_stdout(io.StringIO()):
        td = Path(td)
        if "ludb157_idt" in cases:
            df = ecg.load_and_process(str(_ludb_csv(td)), mode="12ch", fs=500, transform="IDT", use_zapline=False)
            out["ludb157_idt"] = _chain(df, edr=False)
        if "synth_easi_zapline" in cases:
            df = ecg.load_and_process(str(_synth_easi_csv(td)), mode="easi", fs=250, use_zapline=True)
            out["synth_easi_zapline"] = _chain(df, edr=True)
        if "app" in cases:
            rs = np.random.RandomState(7)
            x = np.cumsum(rs.standard_normal(130 * 120)) * 0.01 + 0.1 * rs.standard_normal(130 * 120)
            y = fir_bandpass([x], fs=130, hp_cutoff=1.5, hp_taps=201, lp_cutoff=37.5, lp_taps=21)[0]
            rr = 0.9 + 0.05 * np.sin(np.arange(300) / 4.0) + 0.02 * rs.standard_normal(300)
            hrv = compute_hrv_full(rr * 1000)
            out["app"] = {"fir130": {"y": _table(pd.DataFrame({"y": y}))["y"], "y_first": _values(y[:5]),
                                     "y_mid": _values(y[7000:7005])},
                          "baevsky": {"SI": [float(compute_baevsky_stress_index(rr))]},
                          "hrv": {k: [float(v)] for k, v in hrv.items() if np.isscalar(v)}}
    return out


# ── Vergleich ───────────────────────────────────────────────────────────────

def _leaves(d, prefix=""):
    for k, v in d.items():
        if isinstance(v, dict):
            yield from _leaves(v, f"{prefix}{k}/")
        else:
            yield f"{prefix}{k}", v


def _differences(ref: dict, cur: dict) -> list:
    r, c = dict(_leaves(ref)), dict(_leaves(cur))
    bad = [f"fehlt: {k}" for k in sorted(set(r) - set(c))] + [f"neu: {k}" for k in sorted(set(c) - set(r))]
    for k in sorted(set(r) & set(c)):
        a, b = r[k], c[k]
        if len(a) != len(b) or [x is None for x in a] != [x is None for x in b]:
            bad.append(f"{k}: Form/NaN {a[:6]} != {b[:6]}")
            continue
        fa = [x for x in a if x is not None]
        fb = [x for x in b if x is not None]
        # Zusammenfassung [n_nan, mean, std, min, max] oder Einzelwerte; Maßstab = größter Betrag der Referenz
        is_summary = len(a) == 5 and isinstance(a[0], int) and not isinstance(a[0], bool)
        if is_summary and a[0] != b[0]:
            bad.append(f"{k}: nicht-endliche Werte {a[0]} != {b[0]}")
            continue
        vals_a, vals_b = (fa[1:], fb[1:]) if is_summary else (fa, fb)
        scale = max([abs(x) for x in vals_a] + [0.0])
        tol = RTOL_SCALE * scale + ATOL
        dev = max([abs(x - y) for x, y in zip(vals_a, vals_b)] + [0.0])
        if not dev <= tol or any(math.isnan(x) for x in vals_b):
            bad.append(f"{k}: Abweichung {dev:.3g} > {tol:.3g} (Referenz {vals_a[:3]}, jetzt {vals_b[:3]})")
    return bad


@pytest.fixture(scope="module")
def reference():
    return json.loads(REFERENCE.read_text())


@pytest.mark.parametrize("case", ["ludb157_idt", "synth_easi_zapline", "app"])
def test_results_match_reference(case, reference):
    if case == "synth_easi_zapline":
        pytest.importorskip("meegkit", reason="ZapLine braucht meegkit (Extra `zapline`)")
    cur = compute_results((case,))[case]
    bad = _differences(reference[case], cur)
    assert not bad, f"{len(bad)} Abweichungen, z. B.:\n" + "\n".join(bad[:15])


def test_reference_covers_enough(reference):
    # Schutz gegen eine versehentlich leere oder gekürzte Referenzdatei
    assert len(reference["ludb157_idt"]["r_peaks"]) >= 8
    assert len(reference["synth_easi_zapline"]["r_peaks"]) >= 60
    assert sum(1 for _ in _leaves(reference)) > 500


if __name__ == "__main__":
    if "--write" not in sys.argv:
        sys.exit("Referenz neu schreiben:  python tests/test_regression.py --write")
    REFERENCE.parent.mkdir(exist_ok=True)
    REFERENCE.write_text(json.dumps(compute_results(), indent=1, sort_keys=True, allow_nan=False) + "\n")
    print(f"geschrieben: {REFERENCE}")
