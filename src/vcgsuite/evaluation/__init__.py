"""Auswertung von Detektoren gegen Mehrableitungs-Referenzen (Auswerteprotokolle, an LUDB entwickelt)."""
from .delineation import (WAVES, beat_references, evaluate_record, fit_trivial_offsets, global_reference, lead_times, summarize,
                          trivial_detector)

__all__ = ["WAVES", "beat_references", "evaluate_record", "fit_trivial_offsets", "global_reference", "lead_times", "summarize",
           "trivial_detector"]
