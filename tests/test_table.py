"""`loop_table`: Rust-Kern (`vcgcore`, optional) gegen die Python-Funktionen, und Spalten gegen die Einzelfunktionen."""

import re
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import vcgsuite as ecg
from test_regression import _ludb_csv, _synth_easi_csv
from vcgsuite.features.loop import compute_vcg_dir_features, compute_vcg_morph_features, geometry_frame, loop_table
from vcgsuite._core import CORE_VERSION, core
from vcgsuite.annotation import add_global_boundaries, global_boundaries
from vcgsuite.features.loop.table import MARKS

RTOL = 1e-9          # bezogen auf den größten Betrag der Spalte


def _chain(path, **kw):
    df, dt = ecg.compute_vcg_kinematics(ecg.load_and_process(str(path), sep=";", remove_hum=False, **kw))
    rp, _ = ecg.detect_r_peaks(df)
    ann = ecg.annotate_all_beats(df, rp, ecg.detect_r_turn(df, rp)[0])
    df.attrs["fs"] = 1.0 / dt
    return geometry_frame(df), ann, ecg.compute_beat_rotation(ann, df)


@pytest.fixture(scope="module", params=["ludb", "easi", "verrauscht", "schnell"])
def chain(request, tmp_path_factory):
    d = tmp_path_factory.mktemp("table")
    if request.param == "ludb":                             # echte Aufnahme, 12 Kanäle, 500 Hz
        return _chain(_ludb_csv(d), mode="12ch", fs=500)
    if request.param == "schnell":                          # 180/min: keine Ruhestrecke, also nirgends eine Grundlinie D
        geo, ann, df_r = _chain(_synth_easi_csv(d, rr=np.full(400, 1 / 3)), mode="easi", fs=250)
        assert len(ann) > 170
        return geo, ann, df_r
    geo, ann, df_r = _chain(_synth_easi_csv(d), mode="easi", fs=250)
    if request.param == "verrauscht":                       # Rauschen, verschobene und fehlende Marken
        rng = np.random.default_rng(1)
        for c in ("X", "Y", "Z"):
            geo[c] += rng.normal(0, 0.3 * geo[c].std(), len(geo))
        for c in MARKS:
            ann[c] += rng.normal(0, 0.012, len(ann))
            ann.loc[rng.random(len(ann)) < 0.08, c] = np.nan
    return geo, ann, df_r


needs_core = pytest.mark.skipif(core() is None, reason="Rust-Kern vcgcore nicht installiert (pip install ./rust)")


@needs_core
def test_core_equals_python(chain):
    a, b = loop_table(*chain, engine="python"), loop_table(*chain, engine="rust")
    assert list(a.columns) == list(b.columns) and len(a) == len(b) == len(chain[1])
    for c in a.columns:
        x, y = a[c].to_numpy(float), b[c].to_numpy(float)
        np.testing.assert_array_equal(np.isnan(x), np.isnan(y), err_msg=c)
        np.testing.assert_allclose(y, x, rtol=0, atol=RTOL * np.nanmax(np.abs(x), initial=1e-12), err_msg=c)


@needs_core
def test_core_boundaries_equal_python(chain, monkeypatch):
    geo, ann, _ = chain
    a = add_global_boundaries(ann, geo)
    monkeypatch.setattr(global_boundaries, "core", lambda: None)
    b = add_global_boundaries(ann, geo)
    for c in [c for c in b if c not in ann]:
        np.testing.assert_allclose(a[c].to_numpy(float), b[c].to_numpy(float), rtol=0, atol=1e-10, err_msg=c)


@needs_core
@pytest.mark.parametrize("n, w", [(5000, 2500), (5000, 2501), (900, 2500), (300, 1), (300, 2), (1500, 2500)])
def test_core_rolling_quantile_equals_pandas(n, w):
    x = np.round(np.random.default_rng(n + w).gamma(1.0, size=n), 2)              # gerundet: viele gleiche Werte
    want = pd.Series(x).rolling(w, center=True, min_periods=w // 2).quantile(0.95).to_numpy()
    np.testing.assert_allclose(core().rolling_quantile(x, w, 0.95), want, rtol=1e-14)


def test_python_table_equals_single_functions(chain):
    tab = loop_table(*chain, engine="python")
    for f in (compute_vcg_morph_features, compute_vcg_dir_features):
        one = f(*chain[:2])
        assert set(one.columns) <= set(tab.columns)
        np.testing.assert_array_equal(tab[one.columns].to_numpy(float), one.to_numpy(float))


def test_engine_is_checked(chain):
    with pytest.raises(ValueError):
        loop_table(*chain, engine="c")


def test_versions_match():
    """Kern, Extra `rust` und `CORE_VERSION` gehören zusammen."""
    root = Path(__file__).resolve().parents[1]
    assert re.search(r'^version = "(.+)"', (root / "rust" / "Cargo.toml").read_text(encoding="utf-8"), re.M)[1] == CORE_VERSION
    assert f'"vcgcore=={CORE_VERSION}"' in (root / "pyproject.toml").read_text(encoding="utf-8")


def test_wrong_or_disabled_core_is_not_used(monkeypatch):
    monkeypatch.delenv("VCGSUITE_NO_RUST", raising=False)
    monkeypatch.setitem(sys.modules, "vcgcore", types.SimpleNamespace(__version__="0.0.1"))
    with pytest.warns(RuntimeWarning, match="passt nicht"):
        assert core() is None
    good = types.SimpleNamespace(__version__=CORE_VERSION)
    monkeypatch.setitem(sys.modules, "vcgcore", good)
    assert core() is good
    monkeypatch.setenv("VCGSUITE_NO_RUST", "1")
    assert core() is None
