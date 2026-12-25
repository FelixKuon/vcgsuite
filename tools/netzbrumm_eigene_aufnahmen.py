"""Netzbrummen an eigenen EASI-Aufnahmen pruefen: ZapLine gegen remove_mains.

    python tools/netzbrumm_eigene_aufnahmen.py ORDNER [--netz 50] [--sep ";"]

Braucht vcgsuite vom Branch claude/zapline (oder neuer). Liest alle .txt/.csv mit den Spalten R, M, L (250 Hz, mV), auch in Unterordnern,
aendert und speichert nichts, sendet nichts. Ausgegeben werden nur Zahlen, keine Dateinamen und keine Signale.
Massstab ist das nur gefilterte Signal (in der Mitte der Aufnahme bleiben vom Brummen dort 0,6 %)."""
import argparse
import contextlib
import io
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import vcgsuite as ecg
from vcgsuite.features.loop.table import loop_table
from vcgsuite.preprocessing.filter import ANNOTATION_HP, fir_bandpass
from vcgsuite.preprocessing.mains import remove_mains, zapline_dss
from vcgsuite.transform.easi2frank import easi_to_frank_xyz

FS, MAX_S, RAND_S = 250, 180, 5


def kette(x):
    a, g = fir_bandpass(list(x.T), fs=FS, **ANNOTATION_HP), fir_bandpass(list(x.T), fs=FS)
    df = pd.DataFrame(dict(zip(["Time", "X", "Y", "Z", "Xg", "Yg", "Zg", "V_IS", "V_ES", "V_AS", "V_IS_g", "V_ES_g", "V_AS_g"],
                               [np.arange(len(x)) / FS, *easi_to_frank_xyz(*a), *easi_to_frank_xyz(*g), *a, *g])))
    df.attrs["fs"] = FS
    k, _ = ecg.compute_vcg_kinematics(df)
    k.attrs["fs"] = FS
    rp, _ = ecg.detect_r_peaks(k)
    ann = ecg.annotate_all_beats(k, rp, ecg.detect_r_turn(k, rp)[0])
    rot = ecg.compute_beat_rotation(ann, k)
    return np.column_stack(g), ann, rot, loop_table(k, ann, rot)


def vergleich(x, y, ref):
    g0, a0, r0, l0 = ref
    g1, a1, r1, l1 = kette(y)
    t0, t1 = a0["t_R_peak+"].to_numpy(), a1["t_R_peak+"].to_numpy()
    i = np.abs(t0[:, None] - t1).argmin(axis=1)
    m = (t0 > RAND_S) & (t0 < len(x) / FS - RAND_S)
    treffer = m & (np.abs(t0 - t1[i]) < 0.06)
    p95 = lambda v: float(np.nanpercentile(np.abs(v[treffer]), 95)) if np.isfinite(v[treffer]).any() else np.nan
    e = (g1 - g0)[RAND_S * FS:-RAND_S * FS]
    return {"Fehler uV RMS": 1000 * np.sqrt((e ** 2).mean()), "Fehler uV max": 1000 * np.abs(e).max(),
            "Schlaege fehlen %": 100 * (1 - treffer.sum() / max(1, m.sum())), "R ms": 1000 * p95(t1[i] - t0),
            "T-Ende ms": 1000 * p95(a1["t_T_off"].to_numpy()[i] - a0["t_T_off"].to_numpy()),
            "QRS-Dauer ms": p95(l1["QRS_dur_ms"].to_numpy()[i] - l0["QRS_dur_ms"].to_numpy()),
            "|R| %": 100 * p95(r1["Rpeak_r"].to_numpy()[i] / r0["Rpeak_r"].to_numpy() - 1),
            "QRS-T-Winkel Grad": p95(l1["theta_QRS_T_svd_rcanon"].to_numpy()[i] - l0["theta_QRS_T_svd_rcanon"].to_numpy())}


def lesen(f, sep):
    try:
        d = pd.read_csv(f, sep=sep, usecols=["R", "M", "L"])[["R", "M", "L"]].to_numpy(float)
    except Exception:                                                    # andere Datei
        return None
    a = max(0, (len(d) - MAX_S * FS) // 2)                               # bis zu 3 min aus der Mitte
    d = d[a:a + MAX_S * FS]
    return d if len(d) >= 30 * FS and np.isfinite(d).all() and d.std(axis=0).min() > 0 else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ordner")
    p.add_argument("--netz", type=float, default=50.0)
    p.add_argument("--sep", default=";")
    o = p.parse_args()
    dateien = [f for f in sorted(Path(o.ordner).expanduser().rglob("*")) if f.suffix.lower() in (".txt", ".csv")]
    zeilen, brumm, fehler, uebergangen, n = [], [], 0, 0, 0
    for f in dateien:
        x = lesen(f, o.sep)
        if x is None:
            uebergangen += 1
            continue
        try:
            with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                neu = np.column_stack(remove_mains(list(x.T), FS, o.netz))
                ref = kette(x)
                paar = [("ZapLine", vergleich(x, zapline_dss(x, FS, o.netz), ref)), ("remove_mains", vergleich(x, neu, ref))]
        except Exception:
            fehler += 1
            continue
        n += 1
        brumm.append(1000 * np.sqrt(2 * ((x - neu)[RAND_S * FS:-RAND_S * FS] ** 2).mean(axis=0)).max())
        zeilen += [dict(Aufnahme=n, Verfahren=v, **w) for v, w in paar]
    print(f"{n} Aufnahmen gerechnet, {uebergangen} Dateien uebergangen (andere Spalten, zu kurz, Luecken), {fehler} mit Rechenfehler")
    if not n:
        return
    d = pd.DataFrame(zeilen).drop(columns="Aufnahme")
    print("Netzbrummen, Amplitude in uV (Median / max): %.1f / %.1f\n" % (np.median(brumm), max(brumm)))
    print("Abweichung vom nur gefilterten Signal (je Aufnahme 95. Perzentil der Schlaege):")
    print(d.groupby("Verfahren", sort=False).agg(["median", "max"]).T.round(2).to_string())


if __name__ == "__main__":
    main()
