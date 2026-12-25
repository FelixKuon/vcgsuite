"""Lange Aufnahmen (bis 24 h und mehr) mit begrenztem Speicher auswerten.

Die Kette der Bibliothek rechnet auf dem ganzen Signal und braucht dafür rund 1 GB je Stunde (250 Hz). Hier läuft dieselbe Kette in festen
Blöcken (`BLOCK_S`) mit Rand auf beiden Seiten (`MARGIN_S`); behalten werden nur die Schläge, deren R-Zacke im Kern eines Blocks liegt:

    rec = LongRecording.from_file("holter.txt", mode="easi", fs=250)
    beats = rec.analyze()                   # .annotations, .rotation, .table: eine Zeile je Schlag, Zeiten ab Aufnahmebeginn
    df = rec.window(3600, 3660)             # Signalausschnitt wie `df_analysis` (mit Kinematik), bei Bedarf gerechnet

Das Rohsignal liegt in einer temporären Datei ohne Namen (verschwindet mit dem Objekt; 24 h EASI bei 250 Hz: 0,5 GB), nicht im Arbeitsspeicher.

Was gleich bleibt und was nicht, gegenüber der Rechnung am Stück: Brumm-Entfernung, Filter, Wellengrenzen, Merkmale und Grundlinien hängen nur von der Umgebung
eines Schlags ab; der Rand ist dafür reichlich. Von der ganzen Aufnahme hängt nur `P_sim_m3` ab (Vergleich mit den Schlägen des Blocks), mit
`remove_hum="zapline"` auch die ZapLine-Komponente (je Block statt einmal). Dafür ist der Block bei langen Aufnahmen eher die bessere Bezugsgröße, weil sich die Elektrodenlage über Stunden ändert. Die Zeitachse beginnt in jedem Block bei 0, damit Fenster in ms überall auf dieselbe Zahl Abtastpunkte runden.
"""

from __future__ import annotations

import contextlib
import io
import tempfile
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable, Iterable, Optional

import numpy as np
import pandas as pd

from ._timeaxis import EDGE_S
from .annotation import add_global_boundaries, annotate_all_beats
from .beats import compute_beat_rotation
from .config import FS, LEAD_ORDER
from .detection import detect_r_peaks, detect_r_turn
from .features.loop import geometry_frame, loop_table
from .kinematics import compute_vcg_kinematics
from .pipeline import process_signals

BLOCK_S = 1800.0         # Kern eines Blocks
MARGIN_S = 60.0          # Rand auf jeder Seite: Filter (~10 s), R-Zacken-Schwelle (5 s), Nachbarschläge
MIN_TAIL_S = 300.0       # ein kürzerer Rest am Ende kommt zum vorletzten Block
CHUNK_ROWS = 1_000_000   # Zeilen je Leseschritt
MIN_BEATS = 3            # Block mit weniger Schlägen (Elektrode ab): keine Auswertung
SAME_BEAT_S = 0.2        # zwei Zacken näher beieinander sind derselbe Schlag (Blockgrenze); kleinster Abstand in `detect_r_peaks`
EASI_COLS = ("R", "M", "L")


@dataclass
class LongBeats:
    """Ergebnis je Schlag; `beat_id` läuft über die ganze Aufnahme durch, alle Tabellen haben dieselben Zeilen."""
    annotations: pd.DataFrame            # wie `annotate_all_beats`, mit `boundaries=True` auch die globalen Grenzen
    rotation: pd.DataFrame               # wie `compute_beat_rotation`
    table: Optional[pd.DataFrame]        # wie `loop_table` (None mit `features=False`)
    skipped: list = field(default_factory=list)      # [(Start s, Ende s, Grund)] nicht auswertbare Blöcke
    extra: Optional[pd.DataFrame] = None             # Ergebnis von `per_block`, gleiche Zeilen


def _spool(chunks: Iterable, n_ch: int):
    """Stücke [Zeit x Kanal] nacheinander in eine namenlose temporäre Datei schreiben -> (memmap [Zeit x Kanal], Zahl ersetzter Werte)."""
    f = tempfile.TemporaryFile(prefix="vcgsuite_")
    n = bad = 0
    last = np.zeros(n_ch)
    for x in chunks:
        x = np.asarray(x, float).reshape(-1, n_ch)
        miss = ~np.isfinite(x)
        if miss.any():                                                     # Lücken: linear, am Rand der letzte gültige Wert
            bad += int(miss.any(axis=1).sum())
            i = np.arange(len(x))
            for c in np.flatnonzero(miss.any(axis=0)):
                ok = ~miss[:, c]
                x[~ok, c] = np.interp(i[~ok], i[ok], x[ok, c], left=last[c]) if ok.any() else last[c]
        if len(x):
            last = x[-1]
            f.write(x.tobytes())
            n += len(x)
    f.flush()
    if n == 0:
        raise ValueError("Keine Messwerte.")
    return np.memmap(f, dtype=np.float64, mode="r", shape=(n, n_ch)), bad


class LongRecording:
    """Rohsignal einer Aufnahme mit blockweiser Verarbeitung. `options`: Filter- und Transformationsparameter von `process_signals`."""

    def __init__(self, signals: Iterable, mode: str, fs: float = FS, *, lead_order: list = LEAD_ORDER, block_s: float = BLOCK_S,
                 margin_s: float = MARGIN_S, **options):
        """`signals`: Array [Zeit x Kanal] oder Folge solcher Stücke; Kanäle V_IS, V_ES, V_AS ("easi") bzw. `lead_order` ("12ch")."""
        if mode not in ("easi", "12ch"):
            raise ValueError(f"mode muss 'easi' oder '12ch' sein, nicht '{mode}'.")
        if block_s < 4 * margin_s or margin_s < 15:
            raise ValueError("block_s mindestens 4 x margin_s, margin_s mindestens 15 s.")
        self.mode, self.fs, self.lead_order = mode, fs, list(lead_order)
        n_ch = 3 if mode == "easi" else len(self.lead_order)
        self.raw, self.n_filled = _spool([signals] if isinstance(signals, np.ndarray) else signals, n_ch)
        self.options = dict(options, lead_order=self.lead_order)
        self._margin = int(round(margin_s * fs))
        size, n = int(round(block_s * fs)), len(self.raw)
        edges = list(range(0, n, size))
        if len(edges) > 1 and n - edges[-1] < MIN_TAIL_S * fs:
            edges.pop()
        self._cores = list(zip(edges, [*edges[1:], n]))
        self._cache: OrderedDict = OrderedDict()                          # zuletzt gebrauchte Blöcke für `window`
        self._lock = threading.Lock()

    @classmethod
    def from_file(cls, filepath, mode: str, fs: float = FS, sep: str = ";", start_sec: float = 0, duration: float | None = None,
                  easi_cols=EASI_COLS, lead_order: list = LEAD_ORDER, **kw) -> "LongRecording":
        """Textdatei stückweise lesen (Spalten wie `load_and_process`)."""
        cols = list(easi_cols) if mode == "easi" else list(lead_order)
        a = int(start_sec * fs)
        n = None if duration is None else int(duration * fs)

        def chunks():
            with pd.read_csv(filepath, sep=sep, usecols=cols, chunksize=CHUNK_ROWS, nrows=n,
                             skiprows=range(1, a + 1) if a else None) as reader:
                for df in reader:
                    yield df[cols].to_numpy(float)
        return cls(chunks(), mode, fs, lead_order=lead_order, **kw)

    @property
    def duration(self) -> float:
        return len(self.raw) / self.fs

    @property
    def n_blocks(self) -> int:
        return len(self._cores)

    def block(self, k: int) -> tuple[pd.DataFrame, float, tuple[float, float]]:
        """Block `k` samt Rand: (`df_analysis` mit Kinematik und Zeit ab 0, Beginn des Ausschnitts in s, Kern [von, bis) in s ab Ausschnitt)."""
        a, b = self._cores[k]
        lo, hi = max(0, a - self._margin), min(len(self.raw), b + self._margin)
        x = np.asarray(self.raw[lo:hi], dtype=float)
        df = process_signals([x[:, c].copy() for c in range(x.shape[1])], np.arange(hi - lo) / self.fs, self.mode, self.fs, **self.options)
        df, _ = compute_vcg_kinematics(df)
        return df, lo / self.fs, ((a - lo) / self.fs, (b - lo) / self.fs)

    # ── Signalausschnitte ─────────────────────────────────────────────────
    def _cached(self, k: int) -> tuple:
        with self._lock:
            if k not in self._cache:
                self._cache[k] = self.block(k)
                while len(self._cache) > 2:
                    self._cache.popitem(last=False)
            self._cache.move_to_end(k)
            return self._cache[k]

    def window(self, t0: float, t1: float) -> pd.DataFrame:
        """Signal in [t0, t1] s, Spalten und Werte wie in den Blöcken der Auswertung, `Time` ab Aufnahmebeginn."""
        i, j = max(0, int(np.floor(t0 * self.fs))), min(len(self.raw), int(np.ceil(t1 * self.fs)) + 1)
        parts = []
        for k, (a, b) in enumerate(self._cores):
            lo, hi = max(i, a), min(j, b)
            if hi > lo:
                df, start, _ = self._cached(k)
                s = int(round(start * self.fs))
                part = df.iloc[lo - s:hi - s].copy()
                part["Time"] = np.arange(lo, hi) / self.fs
                parts.append(part)
        if not parts:
            raise ValueError(f"Fenster {t0:.1f}-{t1:.1f} s liegt außerhalb der Aufnahme (0-{self.duration:.1f} s).")
        out = parts[0] if len(parts) == 1 else pd.concat(parts)
        out = out.reset_index(drop=True)
        out.attrs = dict(mode=self.mode, fs=self.fs, **({"transform": self.options.get("transform", "IDT")} if self.mode == "12ch" else {}))
        return out

    # ── Auswertung ────────────────────────────────────────────────────────
    def _beats(self, k: int, features: bool, boundaries: bool, per_block) -> tuple:
        a, b = self._cores[k]
        if np.ptp(self.raw[a:b], axis=0).max() == 0:
            return None, (a / self.fs, b / self.fs, "kein Signal (konstant)")
        df, start, (a, b) = self.block(k)
        try:
            r = detect_r_peaks(df)[0]
        except (ValueError, IndexError):                                    # kein einziger Schlag
            r = np.array([])
        core = (r >= a) & (r < b)
        if core.sum() < MIN_BEATS:
            return None, (start + a, start + b, f"nur {int(core.sum())} Herzschläge erkannt")
        ann = annotate_all_beats(df, r, detect_r_turn(df, r)[0])
        rot = compute_beat_rotation(ann, df)
        geo = geometry_frame(df) if features else None
        tab = loop_table(geo, ann, rot) if features else None
        extra = per_block(df, ann, rot, tab) if per_block is not None else None
        if boundaries:
            ann = add_global_boundaries(ann, df)
        out = []
        for frame in (ann, rot, tab, extra):
            if frame is None:
                out.append(None)
                continue
            if len(frame) != len(core):
                raise ValueError("Jede Tabelle braucht genau eine Zeile je Schlag des Blocks.")
            frame = frame[core].copy()
            # Zeitpunkte: Block -> Aufnahme; auf 1 ns gerundet treffen Marken auf Abtastpunkten genau die Werte von `window(...)["Time"]`
            for c in [c for c in frame.columns if c.startswith("t_")]:
                frame[c] = (frame[c] + start).round(9)
            out.append(frame)
        return out, None

    def analyze(self, features: bool = True, boundaries: bool = True, workers: int = 1, progress: Optional[Callable[[float], None]] = None,
                per_block: Optional[Callable] = None) -> LongBeats:
        """Alle Blöcke auswerten. `workers`: Blöcke gleichzeitig (je rund 0,4 GB bei 250 Hz EASI). `progress(Anteil)` nach jedem Block.
        `per_block(df, annotations, rotation, table)`: eigene Merkmale mit einer Zeile je Schlag des Blocks (Zeitspalten `t_*` ab
        Blockbeginn), landen in `LongBeats.extra`."""
        parts, skipped = [], []

        def run(k):
            return self._beats(k, features, boundaries, per_block)
        with contextlib.redirect_stdout(io.StringIO()):                     # die Einzelfunktionen drucken Zusammenfassungen
            if workers > 1 and self.n_blocks > 1:
                with ThreadPoolExecutor(workers) as ex:
                    results = ex.map(run, range(self.n_blocks))
                    self._collect(results, parts, skipped, progress)
            else:
                self._collect(map(run, range(self.n_blocks)), parts, skipped, progress)
        if not parts:
            raise ValueError("Keine Herzschläge erkannt.")
        frames = [None if parts[0][i] is None else pd.concat([p[i] for p in parts], ignore_index=True) for i in range(4)]
        t = frames[0]["t_R_peak+"].to_numpy(float)
        keep = np.r_[True, np.diff(t) > SAME_BEAT_S - EDGE_S]               # Blockgrenze mitten auf einer Zacke
        for i, frame in enumerate(frames):
            if frame is not None:
                frames[i] = frame = frame[keep].reset_index(drop=True)
                frame["beat_id"] = np.arange(len(frame))
        frames[1]["RR_ms"] = np.diff(t[keep], prepend=np.nan) * 1000
        return LongBeats(*frames[:3], skipped=skipped, extra=frames[3])

    def _collect(self, results, parts, skipped, progress) -> None:
        for k, (part, skip) in enumerate(results, 1):
            if skip:
                skipped.append(skip)
            else:
                parts.append(part)
            if progress is not None:
                progress(k / self.n_blocks)
