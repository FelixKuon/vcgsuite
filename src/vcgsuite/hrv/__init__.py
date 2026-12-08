"""
vcgsuite.hrv – Herzfrequenzvariabilität (HRV) und EDR (ECG-Derived Respiration).

Migriert aus HRV_helpers.py, HRV_prep.py, HRV_Analysis.py.
Das Dashboard (HRV_Dashboard.py) ist als reine Visualisierung in
`vcgsuite.viz.hrv_dashboard` migriert.

`respiration`: Atemfrequenz mit Suchbereich nach Herzfrequenz, Kombination
mehrerer EDR-Signale (CCA), Bestätigung und Prüfung gegen die Herzfrequenz
(aus der Desktop-App `ecg-breathing-app`, Begründung in docs/atemfrequenz.md).
"""

from .helpers import (
    PNS_REF, PNS_STD, SNS_REF, SNS_STD, BANDS,
    compute_sd1_sd2, compute_baevsky_stress_index,
    compute_psd_welch, band_power,
    compute_hrv_full, compute_rsa_amplitude, compute_rsa_hf_power,
)
from .prep import build_rr_dataframe
from .analysis import (
    FS_INTERP, EDR_CONFIG, RESP_COL,
    extract_edr_signal, compute_rsa_coherence,
)
from .respiration import (
    PRQ_MIN, PRQ_MAX, AGREE_BPM, CcaResult, RespRate, RespScalogram,
    heart_rate_track, hr_resp_band, hr_band_weight, hr_fits,
    edr_series, resp_scalogram, window_ridge_rate,
    cca_channels, cca_resp_rate, choose_resp_rate, estimate_resp_rate,
    theta_wraps, window_theta_wraps,
)

__all__ = [
    "PNS_REF", "PNS_STD", "SNS_REF", "SNS_STD", "BANDS",
    "compute_sd1_sd2", "compute_baevsky_stress_index",
    "compute_psd_welch", "band_power",
    "compute_hrv_full", "compute_rsa_amplitude", "compute_rsa_hf_power",
    "build_rr_dataframe",
    "FS_INTERP", "EDR_CONFIG", "RESP_COL",
    "extract_edr_signal", "compute_rsa_coherence",
    "PRQ_MIN", "PRQ_MAX", "AGREE_BPM", "CcaResult", "RespRate", "RespScalogram",
    "heart_rate_track", "hr_resp_band", "hr_band_weight", "hr_fits",
    "edr_series", "resp_scalogram", "window_ridge_rate",
    "cca_channels", "cca_resp_rate", "choose_resp_rate", "estimate_resp_rate",
    "theta_wraps", "window_theta_wraps",
]
