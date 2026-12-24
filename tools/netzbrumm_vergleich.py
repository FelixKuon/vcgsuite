"""Vergleich der Verfahren gegen Netzbrummen (docs/netzbrumm.md). Aufruf aus dem Projektordner, rund 30 s:

    python tools/netzbrumm_vergleich.py [Zahl der simulierten Personen, Standard 4]

Sauberes Signal + bekanntes Brummen, Verfahren, Standardfilter; Fehler gegen das gefilterte saubere Signal in µV RMS (das Größere aus
QRS ±50 ms und Rest, schlechteste Person). Daten: simulierte Herzvektoren mit Atmung und LUDB 157 (examples/data)."""

import sys
import tempfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import fft as sfft
from scipy.ndimage import uniform_filter1d
from scipy.signal import filtfilt, find_peaks, iirnotch, lfilter, welch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from test_regression import _ludb_csv                                                      # noqa: E402
from vcgsuite.preprocessing.filter import fir_bandpass                                      # noqa: E402
from vcgsuite.preprocessing.mains import _period_mean, remove_mains   # noqa: E402
from vcgsuite.transform.easi2frank import T, W                                             # noqa: E402
from vcgsuite.transform.ecg12_to_frank import MATRICES                                      # noqa: E402

IDT = MATRICES["IDT"]
FRANK_TO_EASI = np.array([[0, 0, -1.], [0, 1, -1], [1, 0, -1]]) @ np.linalg.inv(T @ W)
LAGEN = ["ohne", "10 µV", "200 µV", "Phasen", "schwankt", "49,9 Hz", "wandert", "Sprung", "60 Hz"]


# ── Signale ──────────────────────────────────────────────────────────────────

def person(seed, fs, n_ch, dur=40.0):
    """Herzvektor aus Gauß-Wellen, von der Atmung gedreht und skaliert, auf 3 (EASI) oder 8 Kanäle, 5 µV Rauschen."""
    rng = np.random.default_rng(seed)
    unit = lambda v: v / np.linalg.norm(v)
    t = np.arange(int(fs * dur)) / fs
    f_resp, hr = rng.uniform(0.17, 0.3), rng.uniform(55, 90)
    main = unit(np.array([0.7, 0.6, -0.3]) + 0.35 * rng.standard_normal(3))
    waves = [(-0.17, 0.022, unit(np.array([0.5, 0.7, 0.1]) + 0.3 * rng.standard_normal(3)), 0.13),
             (-0.028, 0.008, unit(rng.standard_normal(3)), 0.25), (-0.008, 0.009, unit(main + 0.5 * rng.standard_normal(3)), 0.6),
             (0.004, 0.010, main, rng.uniform(0.8, 1.5)), (0.026, 0.009, unit(-main + 0.9 * rng.standard_normal(3)), 0.4),
             (0.26, 0.05, unit(main + 0.5 * rng.standard_normal(3)), 0.35)]
    axis, xyz, beat = unit(rng.standard_normal(3)), np.zeros((3, len(t))), 0.6
    while beat < dur - 0.6:
        s = np.sin(2 * np.pi * f_resp * beat)
        for off, width, d, a in waves:
            xyz += np.outer(d + 0.1 * s * np.cross(axis, d), a * (1 + 0.07 * s) * np.exp(-0.5 * ((t - beat - off) / width) ** 2))
        beat += 60 / hr + 0.03 * s + 0.008 * rng.standard_normal()
    x = ((FRANK_TO_EASI if n_ch == 3 else np.linalg.pinv(IDT)) @ xyz).T
    return x + 0.005 * np.sqrt(fs / 250) * rng.standard_normal(x.shape)


def ludb(fs, n_ch):
    x = pd.read_csv(_ludb_csv(Path(tempfile.mkdtemp())), sep=";")[["I", "II", "V1", "V2", "V3", "V4", "V5", "V6"]].to_numpy()
    x = x - x.mean(axis=0)
    return (x if n_ch == 8 else (FRANK_TO_EASI @ IDT @ x.T).T)[::500 // fs]


def brummen(lage, n, fs, n_ch, seed):
    rng = np.random.default_rng(seed + 77)
    t = np.arange(n) / fs
    amp = {"ohne": 0.0, "10 µV": 0.01, "schwankt": 0.1}.get(lage, 0.2)
    f = {"49,9 Hz": 49.9, "60 Hz": 60.0, "wandert": 50 + 0.1 * np.sin(2 * np.pi * t / 20)}.get(lage, 50.0)
    gain, phase = rng.uniform(0.4, 1, n_ch) * rng.choice([1, 1, -1], n_ch), rng.uniform(0, 6)
    if lage == "Phasen":
        phase = rng.uniform(0, 2 * np.pi, n_ch)
    h = amp * gain * np.sin(2 * np.pi * np.cumsum(np.full(n, f) if np.isscalar(f) else f)[:, None] / fs + phase)
    if lage == "schwankt":
        h *= (1 + 0.8 * np.sin(2 * np.pi * t / 8))[:, None]
    if lage == "Sprung":
        h *= rng.uniform(0.05, 1, (4, n_ch))[np.minimum(4 * np.arange(n) // n, 3)]
    return h


# ── ZapLine (bis 0.4.0 Standard in vcgsuite, seit 0.5.0 nur noch hier zum Vergleich) ──────────────────────────────────────────────────────────────────
# Rechenweg nach meegkit.dss.dss_line (https://github.com/nbara/python-meegkit), Copyright (c) 2019, nbara, BSD-3-Clause:
#
# Redistribution and use in source and binary forms, with or without modification, are permitted provided that the following
# conditions are met: 1. Redistributions of source code must retain the above copyright notice, this list of conditions and the
# following disclaimer. 2. Redistributions in binary form must reproduce the above copyright notice, this list of conditions and
# the following disclaimer in the documentation and/or other materials provided with the distribution. 3. Neither the name of the
# copyright holder nor the names of its contributors may be used to endorse or promote products derived from this software without
# specific prior written permission.
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT
# NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL
# THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
# (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
# INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE
# OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

def _line_gain(n: int, fs: float, fline: float) -> np.ndarray:
    """Verstärkung des Schmalbandfilters um fline und alle Harmonischen (Gauß, rund 1 Hz breit), für `rfft`."""
    f = np.fft.fftfreq(n, 1.0 / fs)
    s = (2 * np.pi - 1) / (4 * np.pi)
    g = np.zeros(n)
    for h in range(1, int(fs / 2 // fline) + 1):
        for centre in (-h * fline, h * fline):
            peak = np.exp(-0.5 * ((f - centre) / s) ** 2)
            g += peak / peak.max()
    return 0.5 * (g + g[-np.arange(n)])[:n // 2 + 1]        # das Original nimmt den Realteil: gerader Anteil


def _pca(c: np.ndarray):
    d, v = np.linalg.eigh(c)
    d, v = d[::-1], v[:, ::-1]
    keep = d > 1e-9 * d[0]
    return v[:, keep], d[keep]


def zapline_dss(x: np.ndarray, fs: float, fline: float = 50.0, nremove: int = 1) -> np.ndarray:
    """ZapLine für `x` (Abtastwerte × Kanäle): die `nremove` räumlichen Komponenten mit dem größten Netzanteil werden entfernt.

    Gleich wie ``meegkit.dss.dss_line(x, fline, fs, nremove)[0]`` bis auf Rundung (geprüft gegen meegkit 0.2.0), auch darin, dass der
    Mittelwert je Kanal wegfällt."""
    x = np.asarray(x, float)
    if not np.isfinite(x).all():
        raise ValueError("ZapLine: das Signal enthält NaN oder inf.")
    n = len(x)
    period = fs / fline
    if n < period:
        raise ValueError("ZapLine: das Signal ist kürzer als eine Netzperiode.")
    x = x - x.mean(axis=0)
    # x = gleitendes Mittel über eine Netzperiode + Rest; nur der Rest wird bereinigt
    w = np.r_[np.ones(int(period)), period - int(period)]
    smooth = lfilter(w / w.sum(), 1, x, axis=0)
    rest = x - smooth
    line = 2 * sfft.irfft(sfft.rfft(rest, axis=0) * _line_gain(n, fs, fline)[:, None], n=n, axis=0)
    c0 = rest.T @ rest
    if not c0.any():
        return x
    v, d = _pca(c0)
    white = v / np.sqrt(d)
    u, _ = _pca(white.T @ (line.T @ line) @ white)
    rest = rest - rest.mean(axis=0)
    comp = rest @ (white @ u[:, :nremove])
    comp = comp - comp.mean(axis=0)
    # (n - 1) / n: meegkit teilt die beiden Kovarianzen verschieden (n - 1 und n) und zieht deshalb minimal zu wenig ab
    back = np.linalg.solve(comp.T @ comp, comp.T @ rest) * ((n - 1) / n)
    return smooth + rest - comp @ back


# ── Verfahren: (Signal mV, Abtastrate, Netzfrequenz) -> Signal ───────────────

def sinus(x, fs, fl):
    return np.column_stack(remove_mains(list(x.T), fs, fl))


def _peak(x, fs, fl):
    f, p = welch(x, fs, nperseg=min(len(x), 4 * fs), axis=0)
    return (p[abs(f - fl) <= 0.3].max(axis=0) / np.median(p[(abs(f - fl) > 1.5) & (abs(f - fl) < 6)], axis=0)).max()


def zapline_plus(x, fs, fl):
    """Vereinfacht nach Klug & Kloosterman 2022: je 30 s nur bei nachweisbarem Brummen, mit der tatsächlichen Frequenz."""
    out = x - x.mean(axis=0)
    cuts = np.linspace(0, len(x), max(1, round(len(x) / fs / 30)) + 1).astype(int)
    for a, b in zip(cuts, cuts[1:]):
        seg = out[a:b]
        if _peak(seg, fs, fl) > 4:
            f = np.fft.rfftfreq(16 * len(seg), 1 / fs)
            near = np.where(abs(f - fl) <= 0.3)[0]
            p = (abs(np.fft.rfft(seg * np.hanning(len(seg))[:, None], 16 * len(seg), axis=0)[near]) ** 2).sum(axis=1)
            out[a:b] = zapline_dss(seg, fs, f[near[p.argmax()]]) + seg.mean(axis=0)
    return out


def zapline_mittig(x, fs, fl):
    """ZapLine mit mittigem statt nachlaufendem Mittel."""
    x = x - x.mean(axis=0)
    smooth = _period_mean(x, fs, fl)
    rest = x - smooth
    line = np.fft.irfft(np.fft.rfft(rest, axis=0) * _line_gain(len(x), fs, fl)[:, None], n=len(x), axis=0)
    v, d = _pca(rest.T @ rest)
    white = v / np.sqrt(d)
    comp = rest @ (white @ _pca(white.T @ (line.T @ line) @ white)[0][:, :1])
    return smooth + rest - comp @ np.linalg.solve(comp.T @ comp, comp.T @ rest)


def kerbfilter(x, fs, fl):
    for h in range(1, int((fs / 2 - 1) // fl) + 1):
        x = filtfilt(*iirnotch(h * fl, 30, fs), x, axis=0)
    return x


def levkov(x, fs, fl):
    """Subtraktionsverfahren: in ruhigen Abschnitten x minus Mittel, im QRS der letzte ruhige Wert gleicher Phase."""
    p = round(fs / fl)
    hum = x - _period_mean(x, fs, fl)
    diff = np.zeros_like(x)
    diff[p:] = x[p:] - x[:-p]
    quiet = uniform_filter1d((abs(np.diff(diff, axis=0, append=0)) > 0.03).astype(float), 2 * p + 1, axis=0) < 1e-9
    for c in range(x.shape[1]):
        for k in range(p):
            q, h = quiet[k::p, c], hum[k::p, c].copy()
            last = np.maximum.accumulate(np.where(q, np.arange(len(q)), -1))
            hum[k::p, c] = np.where(last >= 0, h[np.maximum(last, 0)], 0)
    return x - hum


VERFAHREN = {"nur Tiefpass": lambda x, fs, fl: x, "ZapLine": zapline_dss, "ZapLine-plus": zapline_plus, "ZapLine mittig": zapline_mittig,
             "Kerbfilter": kerbfilter, "Levkov": levkov, "remove_mains": sinus}


# ── Auswertung ───────────────────────────────────────────────────────────────

def gefiltert(x, fs):
    return np.column_stack(fir_bandpass(list(x.T), fs=fs))


def qrs_maske(x, fs):
    steil = uniform_filter1d(np.linalg.norm(np.gradient(uniform_filter1d(x, fs // 50, axis=0), axis=0), axis=1), int(0.03 * fs) | 1)
    peaks, _ = find_peaks(steil, distance=int(0.4 * fs), height=0.4 * np.quantile(steil, 0.99))
    m = np.zeros(len(x), bool)
    for p in peaks:
        m[max(0, p - fs // 20):p + fs // 20 + 1] = True
    return m


def auswerten(job):
    wer, fs, n_ch = job
    x = ludb(fs, n_ch) if wer == "LUDB 157" else person(wer, fs, n_ch)
    seed = 8 if wer == "LUDB 157" else wer
    ref, qrs, rows = gefiltert(x, fs), qrs_maske(x, fs), []
    for lage in LAGEN:
        y, fl = x + brummen(lage, len(x), fs, n_ch, seed), 60.0 if lage == "60 Hz" else 50.0
        for name, f in VERFAHREN.items():
            e = 1000 * (gefiltert(f(y, fs, fl), fs) - ref)
            rows.append((wer, fs, n_ch, lage, name, max(np.sqrt((e[m] ** 2).mean()) for m in (qrs, ~qrs))))
    return rows


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    jobs = [(w, fs, c) for w in [*range(n), "LUDB 157"] for fs in (250, 500) for c in (3, 8)]
    with Pool() as pool:
        d = pd.DataFrame(sum(pool.map(auswerten, jobs, 1), []), columns=["wer", "fs", "kanaele", "lage", "verfahren", "uV"])
    for (fs, c), g in d.groupby(["fs", "kanaele"]):
        print(f"\n{fs} Hz, {c} Kanäle, µV RMS, schlechteste Person")
        print(g.pivot_table(index="verfahren", columns="lage", values="uV", aggfunc="max", sort=False)[LAGEN].round(1).to_string())
