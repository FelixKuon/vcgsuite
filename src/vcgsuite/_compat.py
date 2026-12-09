"""Kompatibilität mit mehreren numpy-Versionen (numpy 1.24 bis 2.x)."""

from __future__ import annotations

import numpy as np

# `np.trapz` heißt seit numpy 2.0 `np.trapezoid` (dieselbe Rechnung) und fehlt in neueren numpy-Versionen ganz;
# numpy < 2.0 kennt nur `np.trapz`.
trapezoid = getattr(np, "trapezoid", None) or np.trapz
