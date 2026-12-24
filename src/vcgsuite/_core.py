"""Zugriff auf den optionalen Rust-Kern `vcgcore` (Quelltext: `rust/`, Installation: `pip install "vcgsuite[rust]"`).

Ohne ihn rechnet überall Python. Der Kern bildet die Definitionen genau einer vcgsuite-Version nach; bei einer anderen Version wird er
deshalb nicht benutzt, sonst könnten sich Zahlen unbemerkt unterscheiden."""

from __future__ import annotations

import os
import warnings

CORE_VERSION = "0.5.0"       # muss zu rust/Cargo.toml und zum Extra `rust` in pyproject.toml passen (tests/test_table.py)


def core():
    """Das Modul `vcgcore` oder None (nicht installiert, andere Version oder mit `VCGSUITE_NO_RUST=1` abgeschaltet)."""
    if os.environ.get("VCGSUITE_NO_RUST", "0") not in ("", "0"):
        return None
    try:
        import vcgcore
    except ImportError:
        return None
    found = getattr(vcgcore, "__version__", None)
    if found is None:                                                        # nur ein Ordner gleichen Namens
        return None
    if found != CORE_VERSION:
        warnings.warn(f"vcgcore {found} passt nicht zu dieser vcgsuite (erwartet {CORE_VERSION}); es rechnet Python. "
                      f'Abhilfe: pip install -U "vcgsuite[rust]"', RuntimeWarning, stacklevel=3)
        return None
    return vcgcore
