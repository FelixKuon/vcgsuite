"""Verträglichkeit mit Umgebungen (seit 0.3.0): leichter Import, pandas 3 (Copy-on-Write), numpy 2.

Rein synthetisch, läuft immer (auch in CI).
"""

import subprocess
import sys

import numpy as np
import pandas as pd

from vcgsuite._compat import trapezoid
from vcgsuite.signal_utils import savgol_smooth


def test_import_loads_no_heavy_optional_packages():
    # `import vcgsuite` lud bis 0.2.0 meegkit und darüber scikit-learn, pyriemann und matplotlib.pyplot (mit
    # Bildschirm-Backend). Eigener Prozess, damit andere Tests sys.modules nicht vorbelegen.
    code = (
        "import sys, vcgsuite, vcgsuite.hrv.helpers, vcgsuite.preprocessing.filter, vcgsuite.features, vcgsuite.pipeline\n"
        "heavy = ('meegkit', 'matplotlib', 'sklearn', 'pyriemann', 'statsmodels', 'plotly')\n"
        "print(','.join(m for m in heavy if m in sys.modules))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == ""


def test_savgol_smooth_does_not_modify_series():
    # Bis 0.2.0 schrieb die NaN-Interpolation mit pandas < 3 in die übergebene Series (also in den DataFrame des
    # Aufrufers); mit pandas 3 war das Array schreibgeschützt ("assignment destination is read-only").
    df = pd.DataFrame({"a": [1.0, np.nan, 3.0, 4.0, np.nan, 6.0, 7.0, 8.0], "b": np.arange(8.0)})
    before = df.copy()
    out = savgol_smooth(df["a"], 5, 2)
    pd.testing.assert_frame_equal(df, before)
    assert np.isnan(out[1]) and np.isnan(out[4]) and np.isfinite(out[0])


def test_savgol_smooth_accepts_read_only_array():
    a = np.array([1.0, np.nan, 3.0, 4.0, 5.0, 6.0])
    a.setflags(write=False)
    out = savgol_smooth(a, 5, 2)
    assert np.isnan(out[1]) and not a.flags.writeable


def test_trapezoid_matches_trapezoid_rule():
    x = np.linspace(0.0, 1.0, 101)
    assert np.isclose(trapezoid(x ** 2, x), 1.0 / 3.0, atol=1e-4)
    seg = np.column_stack([np.ones(5), 2 * np.ones(5)])
    assert np.allclose(trapezoid(seg, dx=0.5, axis=0), [2.0, 4.0])
