# ============================================================
#  NETZBRUMMEN
#  remove_mains   Sinus je Kanal und Harmonische, gleitend aus den ruhigen Abschnitten geschätzt und abgezogen
#  Vergleich und Begründung: docs/netzbrumm.md
# ============================================================

from __future__ import annotations

import numpy as np
from scipy.ndimage import convolve1d, uniform_filter1d


FIT_S      = 0.3     # zweimaliges gleitendes Mittel dieser Länge: das Brummen wird aus rund ±0.3 s geschätzt
FIT_PASSES = 2       # zweiter Durchgang auf dem Rest: holt Reste bei Frequenzabweichung und schwankender Stärke
REF_S      = 10.0    # Fenster für die übliche Steilheit des Signals (daran wird der QRS erkannt)
REF_FACTOR = 3.0     # ab dieser Vielfachen der üblichen Steilheit zählt ein Abtastwert kaum noch
FLAT_S     = 0.2     # so lange exakt gleiche Werte: Elektrode ab, dort ist kein Brummen und es wird nichts abgezogen
BLOCK_S    = 300.0   # so lange Stücke werden auf einmal gerechnet


def mains_margin(fs: float) -> int:
    """Rand in Abtastwerten, den ein Block auf jeder Seite mitbringen muss, damit `remove_mains` dasselbe ergibt wie am Stück."""
    return int(np.ceil((REF_S + FIT_PASSES * FIT_S + 0.5) * fs))


def _box(v: np.ndarray, seconds: float, fs: float) -> np.ndarray:
    return uniform_filter1d(v, max(1, int(round(seconds * fs))) | 1, axis=0, mode="constant")


def _period_mean(x: np.ndarray, fs: float, fline: float) -> np.ndarray:
    """Mittiges gleitendes Mittel über eine Netzperiode, auch bei krummer Periode mit Nullstelle genau bei `fline`."""
    m = int(np.ceil((fs / fline - 1) / 2))
    w = 2 * np.pi * fline / fs
    b = np.ones(2 * m + 1)
    b[[0, -1]] = -(1 + 2 * np.cos(w * np.arange(1, m)).sum()) / (2 * np.cos(m * w))
    return convolve1d(x, b / b.sum(), axis=0, mode="nearest")


def _flat(x: np.ndarray, fs: float) -> np.ndarray:
    """Je Kanal: Abschnitte, in denen das Signal mindestens `FLAT_S` lang exakt denselben Wert hat (Elektrode ab)."""
    out = np.zeros(x.shape, bool)
    need = max(2, int(round(FLAT_S * fs)))
    for j in range(x.shape[1]):
        cuts = np.r_[0, np.flatnonzero(np.diff(x[:, j])) + 1, len(x)]
        long = np.diff(cuts) >= need
        out[:, j] = np.repeat(long, np.diff(cuts))
    return out


def _quiet_weight(smooth: np.ndarray, bad: np.ndarray, fs: float) -> np.ndarray:
    """Gewicht je Abtastwert: rund 1 in ruhigen Abschnitten, rund 0 im QRS und bei Bewegungsstörungen.

    Maß ist die Steilheit des vom Brummen befreiten Mittels, alle Kanäle zusammen, im Verhältnis zum Üblichen der Umgebung."""
    k = max(1, int(round(0.008 * fs)))
    slope = np.zeros(len(smooth))
    slope[k:-k] = np.sqrt(((smooth[2 * k:] - smooth[:-2 * k]) ** 2).sum(axis=1))
    slope[bad] = 0.0
    tiny = np.finfo(float).tiny ** 0.25
    usual = (_box(np.sqrt(slope), REF_S, fs) / _box(np.ones(len(slope)), REF_S, fs)) ** 2
    for _ in range(2):
        w = 1.0 / (1.0 + np.minimum(slope / (REF_FACTOR * usual + tiny), 1e6) ** 4)
        w[bad] = 0.0
        usual = _box(w * slope, REF_S, fs) / np.maximum(_box(w, REF_S, fs), 1e-12)
    return np.maximum(_box(w, 0.02, fs), 0.0) ** 2


def _remove_mains_block(x: np.ndarray, fs: float, fline: float) -> np.ndarray:
    n = len(x)
    gap = ~np.isfinite(x)
    if gap.any():
        x = np.where(gap, 0.0, x)
    smooth = _period_mean(x, fs, fline)
    flat = _flat(x, fs)
    bad = gap.any(axis=1) | flat.all(axis=1)
    if bad.any():
        bad = _box(bad.astype(float), 0.1, fs) > 1e-9
    w = _quiet_weight(smooth, bad, fs)
    edge = int(np.ceil(fs / fline / 2)) + max(1, int(round(0.008 * fs)))
    w[:edge] = w[-edge:] = 0.0                                       # dort sind Mittel und Steilheit nur aufgefüllt: nicht mitschätzen
    fit = lambda v: _box(_box(v, FIT_S, fs), FIT_S, fs)
    rest = x - smooth
    out = x.copy()
    t = np.arange(n)
    for h in range(1, int(fs / 2 // fline) + 1):
        if h * fline > fs / 2 - 2:                                   # an der Nyquist-Frequenz sind Sinus und Kosinus nicht trennbar
            break
        phase = 2 * np.pi * ((h * fline / fs * t) % 1.0)
        c, s = np.cos(phase), np.sin(phase)
        wc, ws = w * c, w * s
        cc, ss, cs = fit(wc * c), fit(ws * s), fit(wc * s)
        det = cc * ss - cs * cs
        ok = det > 1e-6                                              # sonst: ringsum nur Störung, dort nichts abziehen
        inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        for j in range(x.shape[1]):
            for _ in range(FIT_PASSES):
                p, q = fit(rest[:, j] * wc), fit(rest[:, j] * ws)
                hum = ((ss * p - cs * q) * c + (cc * q - cs * p) * s) * inv
                rest[:, j] -= hum
                out[:, j] -= hum
    out[flat] = x[flat]
    if gap.any():
        out[gap] = np.nan
    return out


def remove_mains(signals: list, fs: float, fline: float = 50.0) -> list:
    """Netzbrummen und Harmonische abziehen, je Kanal für sich; alles andere bleibt stehen (auch der Mittelwert).

    Je Harmonische wird ein Sinus mit gleitender Stärke und Phase angepasst (gewichtete kleinste Quadrate, rund ±0.3 s). QRS und
    Bewegungsstörungen zählen dabei kaum, dort gilt das Brummen der ruhigen Umgebung. Stärke, Phase und kleine Abweichungen der
    Netzfrequenz (±0.1 Hz) verfolgt das Verfahren so von selbst, ohne Brummen zieht es fast nichts ab.

    Lange Aufnahmen werden stückweise gerechnet, das Ergebnis hängt nicht davon ab. Wer selbst Blöcke bildet, gibt auf jeder Seite
    `mains_margin(fs)` Abtastwerte mehr hinein und schneidet sie danach ab. NaN bleiben NaN und stören die Umgebung nicht, ebenso
    Abschnitte mit exakt konstantem Wert (Elektrode ab), sie bleiben unverändert.

    Parameters
    ----------
    signals : list of np.ndarray
        1D-Signale gleicher Länge, beliebige Kanalzahl und Einheit.
    fs, fline : float
        Abtastrate und Netzfrequenz in Hz.
    """
    if not fline > 0:
        raise ValueError(f"fline muss positiv sein, nicht {fline!r}")
    if not len(signals):
        return []
    n = len(signals[0])
    if n < int(np.ceil(0.2 * fs)) or fline > fs / 2 - 2:             # zu kurz oder Netzfrequenz nicht im Signal enthalten
        return [np.array(s, float) for s in signals]
    out = [np.empty(n) for _ in signals]
    step, margin = int(BLOCK_S * fs), mains_margin(fs)
    for a in range(0, n, step):
        b = min(a + step, n)
        lo, hi = max(0, a - margin), min(n, b + margin)
        y = _remove_mains_block(np.column_stack([np.asarray(s[lo:hi], float) for s in signals]), fs, fline)
        for j, o in enumerate(out):
            o[a:b] = y[a - lo:b - lo, j]
    return out
