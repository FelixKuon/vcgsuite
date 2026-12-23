"""Zugriff auf den optionalen Rust-Kern `vcgcore` (Quelltext: `rust/`). Ohne ihn rechnet überall Python."""

from __future__ import annotations

FUNCTIONS = ("loop_table", "qrs_t_bounds", "p_bounds", "rolling_quantile")


def core():
    """Das Modul `vcgcore` oder None, wenn es fehlt oder nicht zu dieser Version passt."""
    try:
        import vcgcore
    except ImportError:
        return None
    return vcgcore if all(hasattr(vcgcore, f) for f in FUNCTIONS) else None
