# Changelog

## Unveröffentlicht

**Fehlerkorrektur, die Zahlen bei schnellen Rhythmen ändert: `detect_r_peaks` verliert über 150/min nicht mehr jeden zweiten Schlag**
- Zwischen zwei R-Zacken mussten bisher immer 400 ms liegen. Über 150/min fiel deshalb meist jeder zweite Schlag weg (PTB-XL 15526: 14 statt
  26 Schläge, 78 statt 155/min), bei unregelmäßigem Rhythmus schon ab etwa 100/min einzelne. Betroffen sind alle Versionen bis 0.5.0 und alles, was
  auf den R-Zacken aufbaut: Herzfrequenz, RR-Abstände, HRV, Marken und Merkmale.
- **Neu:** Der Mindestabstand folgt dem Takt der Umgebung (Median über 9 Zacken): 65 % des RR-Abstands, höchstens 400 ms (gilt bis rund 97/min), mindestens
  200 ms (300/min). `min_rr_ms` hat dafür den Standardwert `None`. Eine Zahl gilt wie bisher fest für die ganze Aufnahme;
  `min_rr_ms=400.0` gibt die alten Ergebnisse.
- **Gemessen** gegen eine unabhängige Schlagsuche (Geschwindigkeit über 8 Ableitungen). An PTB-XL ist die Regel entwickelt, an CPSC 2018 nur geprüft.
  Fehlende Schläge vorher → nachher:

  | Herzfrequenz | PTB-XL (8458 Aufnahmen) | CPSC 2018 (6875 Aufnahmen) |
  |---|---|---|
  | bis 97/min | 198 → 196 von 82 940 | 761 → 750 von 109 208 |
  | 97 bis 130/min | 347 → 221 von 20 806 | 1466 → 1031 von 25 710 |
  | 130 bis 150/min | 193 → 47 von 1757 | 1157 → 371 von 5314 |
  | 150 bis 200/min | 618 → 72 von 1314 | 2255 → 352 von 5019 |

  Zacken ohne Gegenstück in der Vergleichssuche: PTB-XL 221 → 221, CPSC 1670 → 1766. Die übrigen fehlenden Schläge
  (PTB-XL, über 97/min) liegen je etwa zur Hälfte unter der Höhenschwelle oder kommen früher als 65 % des RR-Abstands.
- **Normale Frequenzen:** Bis 97/min bleiben 12 718 von 12 730 Aufnahmen bitgleich, in den übrigen 12 kommen echte Schläge dazu oder Störungen werden anders
  gezählt. 65 EASI-Aufnahmen (27 103 Schläge, 45 bis 115/min) sind unverändert, ebenso die Regressionsreferenz.
- **Warum nicht einfach ein kleinerer fester Abstand:** Die T-Spitze liegt bei langsamem Puls 300 bis 370 ms nach R. Mit festen 300 ms zählen hohe T-Wellen
  bei 50/min mit (Simulation), mit 250 ms auch in einer echten Aufnahme (LUDB 45). Über 200/min fehlt mit 300 ms wieder jeder zweite Schlag.
- **Grenzen:** Einzelne Frühschläge, die bei normaler Frequenz weniger als 400 ms nach dem vorigen Schlag kommen, fehlen weiterhin. T-Wellen, die im `A_abs`
  mindestens 75 % der R-Höhe haben, können zwischen 90 und 130/min mitzählen, ebenso so hohe Zacken eines
  Vorhofschrittmachers (Simulation; in PTB-XL nicht aufgetreten).
- **Bekannt, nicht geändert:** Die Fenster der T-Marken sind feste Zeiten. Über 140/min liegt `t_T_off` bei 89 % der Schläge hinter der nächsten R-Zacke
  (47 PTB-XL-Aufnahmen), `QT_ms` ist dort unbrauchbar, und meist fehlt die Grundlinie D (`VD_*` und `*_D` sind NaN). Vorher sah das nur
  besser aus, weil jeder zweite Schlag fehlte.
- `LongRecording` rechnet mit derselben Regel, blockweise wie am Stück; zwei Schläge in genau 200 ms Abstand gelten nicht mehr als doppelt gezählt. Der Rust-Kern
  `vcgcore` ist unverändert.
- `compute_vcg_dir_features` gibt `VD_tt_ang` und `VD_qq_ang` immer zurück (NaN, wenn kein Schlag eine Grundlinie D hat), wie der Rust-Kern.

## 0.5.0 (2026-12-24)

**Zahlen ändern sich**, durch drei Korrekturen: Vorzeichen der VCG-Matrizen, Rundung der Fensterbreiten, Entfernung des Netzbrummens.

**Fehlerkorrektur, die Zahlen ändert:** In allen Matrizen für die VCG-Transformation waren seit 0.1.0 einzelne Vorzeichen falsch (die Beträge
stimmten). Jedes mit 0.1.0 bis 0.4.0 berechnete VCG ist betroffen, aus 12 Kanälen und aus EASI. Ergebnisse vor und nach 0.5.0 nicht
mischen. Wer alte Zahlen reproduzieren muss, pinnt die alte Version.

| Matrix | falsche Vorzeichen | Beleg |
|---|---|---|
| `IDT` (Standard) | 7 von 24 | Edenbrandt & Pahlm 1988; IDT × Dower-Matrix ergibt jetzt die Einheitsmatrix |
| `KORS` | 6 von 24 | Jaros 2019 Tab. 2, Vondrak 2022 Tab. 1 |
| `QLSV` | 9 von 24 | Jaros 2019 Tab. 4, Vondrak 2022 |
| `PLSV` | 7 von 24 | Vondrak 2022 |
| EASI, `T[0, 2]` | −0.109 statt +0.109 | Feild, US-Patent 2002, Gl. (1) |

- **Wirkung bei 12 Kanälen**, gemessen gegen das Frank-VCG der PTB-Datenbank (199 Personen, Mediane, alt → neu): Signalfehler IDT
  104 → 80 µV, KORS 73 → 43 µV, QLSV 85 → 56 µV, PLSV 70 → 54 µV; Fehler im QRS-T-Winkel IDT 13.5° → 13.8°, KORS 11.5° → 6.9°,
  QLSV 14.1° → 8.9°, PLSV 12.4° → 9.0°.
- **Wirkung bei EASI**, nur abgeschätzt (kein Frank-Vergleich): QRS-Achse im Median 14°, QRS-T-Winkel 7°.
- **Unverändert:** Schnittstellen, Standardmatrix (`IDT`), Achsenrichtungen (Z bei 12 Kanälen nach vorn, bei EASI nach hinten positiv) und
  alles, was kein VCG benutzt (Filter, HRV aus RR-Intervallen).
- Neue Tests (`tests/test_transform.py`) prüfen die Matrizen gegen die gedruckten Quellen. Die Regressionsreferenz ist neu geschrieben;
  Einträge ohne VCG (`app`) sind darin gleich geblieben.
- Beispiel-Notebooks und README-Bild neu erzeugt. Die alten Ausgaben stammten aus 0.1.0, die Unterschiede enthalten also auch die
  Änderungen aus 0.2.0 bis 0.4.0. Sie sind vor dem Wechsel zu `remove_mains` entstanden, also noch mit ZapLine und alter Rundung.

**Fehlerkorrektur, die Zahlen ändert: Ergebnisse hängen nicht mehr vom Zeitnullpunkt und der Länge der Aufnahme ab**
- Fensterbreiten wurden
  als ``int(20 ms / dt)`` bzw. ``round(30 ms / dt)`` gerechnet, mit `dt` als gemessenem Median der Zeitschritte. Bei 200, 250, 500 und 1000 Hz
  entschied dessen Rundungsfehler (~1e-13 s), ob ein Punkt mehr oder weniger zählt, ebenso bei Fenstergrenzen genau auf einem Abtastpunkt und
  bei Marken genau zwischen zweien; ebenso der Mindestabstand der R-Zacken (99 oder 100 Abtastpunkte). Zwei echte EASI-Aufnahmen (Long-Term ST Database, je 30 min), nur der Zeitnullpunkt verschoben: T-Ende bei
  9 bis 10 % der Schläge anders (bis 174 ms), S-Ende bei 14 bis 16 %, über 200 von 250 Merkmalsspalten betroffen; jetzt keine. Zeiten, die sich
  um höchstens 1 µs unterscheiden, gelten als gleich (`_timeaxis.EDGE_S`). Gegenüber vorher verschiebt sich vor allem `t_S_off` um einen halben
  Abtastpunkt (rund 90 % der Schläge); Mediane der Merkmale ändern sich kaum (`theta_QT_D` 136,0° → 135,9° bzw. 69,8° → 68,9°), einzelne
  Schläge stärker (95. Perzentil 10°). Damit entfällt die in 0.4.0 unter „Bekannt“ genannte Rundung auf halben Abtastungen.

**Netzbrummen: Standard ist `remove_mains` statt ZapLine, das ändert Zahlen** (Begründung und Messungen: `docs/netzbrumm.md`)
- ZapLine entfernt eine ganze räumliche Komponente. Bei 3 Kanälen gehört dazu immer auch ein Teil des QRS, auch ohne jedes Brummen: auf echten
  EASI-Aufnahmen (LTST, 15 Aufnahmen) im Median 32 µV Fehler, höchstens 309 µV. `preprocessing.remove_mains(signals, fs, fline)` zieht je Kanal
  einen Sinus ab, dessen Stärke und Phase es laufend aus den ruhigen Abschnitten schätzt: dort höchstens 2 µV. Am Anfang und Ende einer
  Aufnahme (2 s) bis 4,5 µV.
- **Wirkung**, zwei echte EASI-Aufnahmen über je 1 h, Unterschied je Schlag (Median / 95. Perzentil): R-Amplitude 1 bis 5 % / 7 bis 11 %, Rotation
  1 bis 3,5° / 4 bis 7°, QRS-T-Winkel 3 bis 5° / 54 bis 71°, QRS-Dauer 6 bis 8 ms / 20 bis 24 ms. Die Wellengrenzen treffen die Marken der
  LUDB praktisch gleich gut wie vorher (F1 höchstens 1 Prozentpunkt niedriger).
- **Neuer Schalter `remove_hum`** in `load_and_process`, `process_signals`, `filter_pipeline`, `filter_pipeline_dual`: `True` (Standard) = `remove_mains`,
  `"zapline"` = ZapLine wie bisher, `False` = nichts. Er ersetzt `use_zapline` und `nremove_zap` (alte Argumente: `TypeError`); aus
  `use_zapline=False` wird `remove_hum=False`. Mehr als eine Komponente entfernt nur noch der direkte Aufruf `zapline(..., nremove=2)`.
  In Ländern mit 60 Hz `fline=60` setzen.
- ZapLine rechnet ohne meegkit (`preprocessing.mains.zapline_dss`), dieselben Werte bis auf Rundung, 2- bis 3-mal so schnell. Das Extra `zapline`
  entfällt; meegkit braucht nur noch der Vergleichstest (Extra `vergleich`). NaN im Signal: `ValueError` statt `AssertionError`.
- Blockweise gleich wie am Stück (`mains_margin(fs)`), 24 h mit 3 Kanälen in rund 20 s.

**Neu: lange Aufnahmen**
- `LongRecording` (`vcgsuite.long`) wertet Aufnahmen über 24 h und mehr in Blöcken zu 30 min mit 60 s Rand aus, statt das
  ganze Signal im Speicher zu halten. 23,8 h EASI (250 Hz, 95 292 Schläge, alle Merkmale, mit Rust-Kern): 57 s und höchstens 1,5 GB mit drei
  Blöcken gleichzeitig. Je 2 h aus zwei echten Aufnahmen: dieselben Schläge, Marken und Merkmale wie am Stück;
  nur `P_sim_m3`/`P_confirmed_m3` vergleichen mit den Schlägen des Blocks und weichen ab.
- `process_signals`: Filter und VCG-Transformation von `load_and_process` für Signale, die schon im Speicher liegen.

**Neu: genauere P-Welle, wahlweise** (Standard unverändert)
- `vcgsuite.annotation.use_m3_p_wave(df_beats)` nach `add_global_boundaries` setzt M3 als `t_P_on/peak/off` ein, alle folgenden Merkmale
  rechnen damit. Ohne gefundenes P stehen dort NaN, die alten Werte bleiben als `t_P_*_lib`. LUDB (60 Aufnahmen, gerade IDs, nur beschreibend):
  `PQ_ms` im Median 98 → 156 ms, Kardiologen in Ableitung II 168 ms.
- `add_global_boundaries` ergänzt `P_sim_m3` (Ähnlichkeit des Abschnitts vor dem QRS mit den übrigen Schlägen, `p_similarity`) und
  `P_confirmed_m3` (M3 findet P und Ähnlichkeit ≥ 0.5). PTB-XL-Test, Anteil der Schläge mit P, Standard / M3 / bestätigt: Sinusrhythmus
  99 / 97 / 92 %, AV-Block 1. Grades 99 / 91 / 85 %, Vorhofflimmern 99 / 86 / 29 %. Die vorab festgelegte Regel ist **nicht** erfüllt
  (AV-Block: Untergrenze 82.0 statt 83 %), deshalb nur Zusatzspalte. Vorhofflattern wird zu 48 % bestätigt. Kein Rhythmusdetektor.

**Schneller**
- Die Annotation rechnet alle Schläge gemeinsam (`annotation/batch.py`) und nur noch die Merkmale, über die abgestimmt wird. Die Grundlinie D
  wird ebenso für alle Schläge auf einmal gesucht (vorher viermal je Schlag, einzeln), die Merkmale greifen auf Arrays statt auf
  DataFrame-Ausschnitte zu. **Dieselben Zahlen bis aufs Bit**: 52 Aufnahmen (EASI, LUDB, PTB-XL), 828 Schläge, 938 604 Werte, Python 3.9.
- Der FIR-Filter faltet per FFT. Gleich bis auf Rundung: vom Rohsignal bis zu den Merkmalen kein Wert mehr als 1e-6 relativ anders, kein
  Zeitpunkt mehr als 1e-13 s, keine anderen NaN.
- Gemessen (synthetische EASI-Aufnahme 250 Hz bzw. PTB-XL 500 Hz, ein Kern, Python 3.9):

  | Aufnahme | Annotation vorher → nachher | gesamt vorher → nachher |
  |---|---|---|
  | 5 min (391 Schläge) | 2,46 s → 0,007 s | 5,6 s → 0,8 s |
  | 20 min (1779 Schläge) | 11,2 s → 0,02 s | 23,9 s → 3,1 s |
  | PTB-XL, 10 s, voller Merkmalssatz | | 0,62 s → 0,14 s |
- `detect_consensus` und `annotate_beat_hierarchical` bleiben als einfache Einzelrechnung, `tests/test_batch.py` prüft die Stapelrechnung dagegen.
  Die Stimmen je Marker stehen jetzt in `kinematics.constants.HIERARCHICAL_STRATEGIES`.

- **Optionaler Rust-Kern `vcgcore`** (`pip install "vcgsuite[rust]"`, Quelltext in `rust/`; fertige Pakete für Linux, macOS und Windows):
  `loop_table` rechnet alle P-, QRS-, T-, `VM_*`- und `VD_*`-Merkmale in einem Aufruf, dazu globale Wellengrenzen und das gleitende Perzentil von `detect_r_peaks`. Ohne den Kern
  oder bei anderer Kern-Version rechnet Python wie bisher; `VCGSUITE_NO_RUST=1` schaltet ihn ab.
  30 min EASI (2104 Schläge), Merkmale: 8,6 s → 0,15 s (mit Vorzeichen der SVD-Achsen aus LAPACK etwa 0,3 s). Werte gleich bis auf 1e-9
  relativ zum größten Wert der Spalte (Test auf LUDB 157, EASI synthetisch, auch verrauscht und mit fehlenden Marken).
- `detect_r_turn` sucht das Fenster per `searchsorted` statt mit einer Maske über das ganze Signal (linear statt quadratisch, dieselben Werte).

## 0.4.0 (2026-12-10)

Atemfrequenz-Modul und lineare Laufzeit bei langen Aufnahmen. **Keine Änderung an bestehenden Zahlen.**

**Neu**
- `vcgsuite.hrv.respiration` (Einstieg `vcgsuite.estimate_resp_rate(df_rr, window)`): Atemfrequenz mit Suchbereich nach
  Herzfrequenz (HF/16 bis HF/2,5, weich gewichtet, Butterworth 2. Ordnung), Kombination von RR, Amplitude und Rotation per
  CCA gegen Sinus-Referenzen (Wert ρ1²·(ρ2² + 0,3²); Rotation ausgelassen, wenn θ bei ±180° springt), Bestätigung durch
  den jeweils anderen Schätzer (≤ 2/min, kein Mittelwert) und Prüfung gegen die Herzfrequenz (`hr_fits`, läuft immer).
  Aus der Desktop-App `ecg-breathing-app` übernommen, gleiche Rechenwege und Konstanten. Begründung, Belege (Simulation,
  Einkanal-Aufnahme bei Belastung) und verworfene Alternativen: `docs/atemfrequenz.md`.
- Bestehende Funktionen (`EDR_CONFIG`, `extract_edr_signal`, `compute_rsa_coherence`) unverändert.

**Schneller (dieselben Ergebnisse)**
- Annotation (`annotate_all_beats`) und schlagweise Merkmale (`compute_p_wave_features`, `build_vagus_features`,
  `compute_qrs_features`, `compute_t_wave_features`, `compute_cycle_features`, `compute_vcg_morph_features`,
  `compute_vcg_dir_features`) fragten je Schlag und Suchfenster die Zeitachse des **ganzen** Signals ab: nächster
  Abtastpunkt per `argmin(|t - x|)`, Zeitfenster per Maske über alle Zeilen, Median der Zeitschritte. Die Laufzeit
  wuchs dadurch quadratisch mit der Aufnahmedauer (Anwendungen mussten lange Aufnahmen in Stücken rechnen).
- Neues internes Modul `vcgsuite._timeaxis`: dieselben Indizes, Zeilen und Werte über `searchsorted` auf der
  aufsteigenden Zeitachse (bei Gleichstand wie `argmin` der erste Index); was nur von der Zeitachse abhängt
  (aufsteigend?, Median der Zeitschritte), wird je Zeitachse einmal berechnet und gemerkt. Ist die Zeitachse nicht
  aufsteigend oder enthält NaN, wird wie bisher über das ganze Signal gerechnet. `features.loop._shared.t2idx` und
  `time_rows` bleiben importierbar.
- Grundlinie D (`baseline_d_window`, `baseline_d`) sucht auf einem Ausschnitt um [vorheriges T-Ende, Q_on] (alle
  Suchfenster und die P-Spitze liegen darin), die T-Welle schneidet ihre Fenster per `time_rows` aus.
- Gemessen (synthetische EASI-Aufnahme 250 Hz wie im Regressionstest, Python 3.10, numpy 1.26, pandas 2.2):

  | Aufnahme | Annotation 0.3.0 → 0.4.0 | Merkmale 0.3.0 → 0.4.0 |
  |---|---|---|
  | 10 min (859 Schläge) | 27,9 s → 13,5 s | 33,8 s → 14,5 s |
  | 20 min (1763 Schläge) | 72,0 s → 29,8 s | 100,9 s → 27,4 s |

  Merkmale = globale Grenzen, P, Vagus, QRS, T, Zyklus mit Grundlinie D, `VM_*`, `VD_*` zusammen. Was bleibt, ist
  fester Aufwand je Schlag (vor allem pandas), wächst also linear. Mit Python 3.12, numpy 2.5, pandas 3.1 bei 20 min:
  Annotation 69,7 s → 24,6 s, Merkmale 78,6 s → 24,2 s.

**Bekannt (unverändert, weil eine Änderung Zahlen ändern würde)**
- `VM_*`/`VD_*` rechnen Fensterlängen als `round(ms / 1000 / dt)` mit `dt` = Median der Zeitschritte. Bei 250 Hz
  liegen 10, 30 und 50 ms genau auf halben Abtastpunkten (2,5 / 7,5 / 12,5); ob auf- oder abgerundet wird, hängt
  dann an der letzten Stelle von `dt` (z. B. 0.004 gegenüber 0.0040000000000000036). Betroffen: `VM_init30_mag`,
  `VD_term10/30/50_*`, `VD_term_speed_ratio`. Wer eine Aufnahme in Stücken rechnet, kann dort andere Werte bekommen
  als auf dem Ganzen; das ist mit 0.4.0 für die Laufzeit nicht mehr nötig. Vorschlag für später: Abtastpunkte aus
  `fs` mit fester Rundungsregel (neue Regressionsreferenz nötig).

**Prüfung**
- Vorher/nachher alle Tabellen Zelle für Zelle (Annotation, globale Grenzen, P, Vagus, QRS, T, Zyklus mit Grundlinie
  D, `VM_*`, `VD_*`) auf der synthetischen EASI-Aufnahme (10 und 20 min) und LUDB 157: **bitgleich**, mit Python 3.10
  (numpy 1.26.4, pandas 2.2.3, scipy 1.13.1) und Python 3.12 (numpy 2.5.5, pandas 3.1.2, scipy 1.18.1). Der
  Regressionstest (`tests/test_regression.py`, Referenz aus 0.2.0) ist unverändert grün.
- Neue Tests: nächster Abtastpunkt gegen `argmin` (Gleichstand, doppelte Zeitstempel, außerhalb, NaN/inf,
  unsortiert, float32), `time_rows`/`values_between` gegen die Maske, gemerkte Prüfung und gemerkter Median je
  Array und Ausschnitt; `tests/test_respiration.py` (34 Tests, simulierte Daten).
- Tests lokal grün in beiden Umgebungen: 111 bestanden, 41 übersprungen (die übersprungenen brauchen die nicht
  versionierten `sample_data`).

## 0.3.0 (2026-12-10)

Verträglichkeit: neuere numpy-/pandas-/scipy-Versionen, Python 3.13 und 3.14, leichter Import. **Keine Änderung an Zahlen.**

**Geändert (Installation)**
- Abhängigkeiten ohne Obergrenzen: `numpy>=1.24`, `pandas>=2.0`, `scipy>=1.10`, `PyWavelets>=1.4` (bisher
  `numpy<2.1`, `pandas<3`, `scipy<1.14`, `PyWavelets<2`). Damit gehen numpy 2.x, pandas 3 und Python 3.13 (für 3.13
  gibt es kein fertiges numpy < 2.1).
- **meegkit ist optional:** neues Extra `zapline` (`pip install "vcgsuite[zapline]"`, auch in `all`). ZapLine bleibt
  Standard in `load_and_process`, `filter_pipeline` und `filter_pipeline_dual` (`use_zapline=True`); ohne meegkit
  bricht `zapline()` mit einem Hinweis auf das Extra bzw. `use_zapline=False` ab. Alles andere braucht meegkit nicht.
- `requires-python >= 3.10` (bisher 3.9; numpy ≥ 2.1, scipy ≥ 1.14 und pandas 3 gibt es für 3.9 nicht, 3.9 ist seit
  Oktober 2025 ohne Sicherheitsupdates). pip wählt auf 3.9 weiter 0.2.0.

**Geändert (Verhalten ohne Einfluss auf Ergebnisse)**
- `import vcgsuite` lädt kein meegkit mehr und damit weder scikit-learn, pyriemann, statsmodels noch
  `matplotlib.pyplot` (das bisher ein Bildschirm-Backend wählte; Anwendungen mussten `MPLBACKEND=Agg` setzen).
  meegkit wird erst in `zapline()` importiert. Importzeit von `vcgsuite.hrv.helpers` gemessen 3.6–4.4 s → 1.8–2.2 s;
  der Rest sind numpy, pandas und scipy selbst.
- `fir_bandpass` und `zapline` schreiben nicht mehr auf stdout, sondern melden über `logging` (Logger
  `vcgsuite.preprocessing.filter`, Stufe INFO; sichtbar mit `logging.basicConfig(level=logging.INFO)`). Hintergrund:
  Windows-Konsolen mit cp1252 scheiterten an „→“, wenn stdout umgeleitet war. Das Paket hängt einen `NullHandler` an
  den Logger `vcgsuite`. Die übrigen Funktionen drucken ihre Übersichten weiter mit `print`.

**Behoben**
- numpy ≥ 2.4: `np.trapz` gibt es nicht mehr (`AttributeError` in den T-Wellen-, P-/QRS-Loop- und Bandleistungs-
  Funktionen; numpy 2.0–2.3 warnten mit `DeprecationWarning`). Jetzt `vcgsuite._compat.trapezoid` (`np.trapezoid`,
  auf numpy < 2.0 `np.trapz`; dieselbe Rechnung).
- `signal_utils.savgol_smooth` schrieb bei einer übergebenen `pd.Series` die NaN-Interpolation in die Series zurück:
  mit pandas < 3 wurden so NaN-Lücken im DataFrame des Aufrufers aufgefüllt (z. B. nach `plot_*_loop_features`), mit
  pandas 3 (Copy-on-Write) brach die Funktion mit „assignment destination is read-only“ ab. Jetzt auf einer Kopie.
  Die geglätteten Werte selbst sind unverändert.

**Prüfung**
- Vorher/nachher auf LUDB 157 (IDT und Kors), einem synthetischen EASI-Signal, der lokalen EASI-Beispielaufnahme und
  den Filterparametern der Studien-App (130 Hz), jeweils mit und ohne ZapLine, 5120 Einzelgrößen: mit denselben
  Bibliotheken (Python 3.10, numpy 1.26.4, pandas 2.2.3, scipy 1.13.1, meegkit 0.1.9) **bitgleich zu 0.2.0**. Mit
  numpy 2.5.5, pandas 3.1.2, scipy 1.18.1 (Python 3.12) Rundungsunterschiede: Median 3e-14 relativ, größte 5e-7
  (an einem Wert nahe null); R-Zacken, Annotationszeiten und NaN-Muster identisch. meegkit 0.1.9 und 0.2.0 liefern
  bitgleiche ZapLine-Ergebnisse.
- Neuer Regressionstest `tests/test_regression.py` mit Referenzwerten aus 0.2.0 (läuft ohne eigene Daten, auch in
  CI); neue Tests für den Import ohne schwere Pakete, Logging statt stdout, ZapLine ohne meegkit, `savgol_smooth`.
- Tests lokal grün (115): Python 3.10 mit numpy 1.26/pandas 2.2/scipy 1.13 und mit numpy 2.2/pandas 2.3/scipy 1.15,
  Python 3.11 mit numpy 2.4/pandas 3.1, Python 3.12 mit numpy 2.5/pandas 3.1/scipy 1.18 (meegkit 0.1.9 und 0.2.0);
  ohne meegkit 71 grün, 44 übersprungen.
- CI (GitHub Actions) grün in allen 29 Jobs: Windows, macOS, Linux × Python 3.10–3.14 × alte (numpy 1.26 bzw.
  2.1 auf 3.13, pandas 2.2, scipy 1.13/1.14) und neue Abhängigkeiten (numpy 2.2–2.5, pandas 2.3–3.1, scipy bis
  1.18), dazu ohne meegkit auf Linux und Windows; der Regressionstest läuft in jedem Job. Die Tests mit den eigenen
  Beispielaufnahmen (`sample_data`, nicht versioniert) laufen nur lokal. CI läuft zusätzlich wöchentlich montags.

## 0.2.0 (2026-12-09)

**Neu**
- `vcgsuite.annotation.add_global_boundaries` (dazu `qrs_bounds_q3`, `t_off_t3`, `p_wave_m3`): optionale globale,
  rotationsinvariante Wellengrenzen auf dem 3D-VCG — QRS-Beginn/-Ende über die Raumgeschwindigkeit (Q3), T-Ende per Tangente an
  ‖V − b‖ (T3), P-Welle über den Abstand von der lokalen Grundlinie (M3, mit T3 als Anker). Neue Spalten `t_Q_on_q3`,
  `t_S_off_q3`, `t_T_off_t3`, `t_P_on_m3`, `t_P_peak_m3`, `t_P_off_m3`; bestehende Spalten bleiben unverändert.
  Prinzip und Validierung: `docs/global_delineation.md`.
- `vcgsuite.features.loop.baseline`: Grundlinie D (flachstes Fenster zwischen vorigem T-Ende und P-Welle), `baseline_d`,
  `geometry_frame`.
- `vcgsuite.features.loop.compute_vcg_morph_features` (`VM_*`): Initial-/Terminalvektoren, Richtung je QRS-Drittel,
  Oktantenanteile, Drehsinn/Fläche je Ebene, ventrikulärer Gradient, ST-Vektor-Verlauf, Hüllvolumen.
- `vcgsuite.features.loop.compute_vcg_dir_features` (`VD_*`): QRS-/T-Spitzenvektoren, Terminalvektoren, frühe/späte T-Hälfte,
  QRS-Dauer aus der Geschwindigkeit, Spannung/Energie, Geschwindigkeiten, Schlag-zu-Schlag-Winkel.
- `vcgsuite.evaluation`: Auswertung von Detektoren gegen Mehrableitungs-Referenzen (je Ableitung, nächste Ableitung, globale
  Grenze, Trivial-Detektor; ganzzahlige Abtastpunkte).
- `theta_QT_D` / `theta_QT_D_kind` in `compute_t_wave_features` und `merge_loop_features`: QRS-T-Winkel ab Grundlinie D.
- `compute_cycle_features(..., baseline='D')`: ST-/Q-Bezug auf Grundlinie D (Standard bleibt `'pq'`); experimentelle
  P-Wellen-Biphasie (`P_frag_count_*`, `P_biphasic_*`, `P_term_*`, `PTF_*`) mit optionalem `df_p`.

**Geändert (Verhalten)**
- **Hochpass-Standard 0.5 Hz statt 1.5 Hz**, Kernlänge an die Abtastrate gebunden (4 s: 1001 Taps bei 250 Hz, 2001 bei
  500 Hz; `hp_taps=None`). `filter_pipeline_dual` und `load_and_process` liefern zwei Signale: Annotation weiter auf
  `ANNOTATION_HP` (1.5 Hz, 201 Taps), Geometrie auf 0.5 Hz (`Xg/Yg/Zg`, `<Kanal>_g`). Zahlen aus 0.1.x reproduziert man mit
  `hp_cutoff=1.5, hp_taps=201`.
- Zero-Phase-FIR ohne `lfilter_zi` (rechnerisch identisch zu `filtfilt`, bei 2001 Taps ~10× schneller); `padlen` bei kurzen
  Aufnahmen begrenzt.

**Bewusst nicht enthalten:** Aktivierungskarten (`activation`), Medianschlag und nicht-dipolare
Merkmale (Forschungsstand, kein Standard).

**Prüfung:** 103 Tests grün; dieselbe Verarbeitungskette ist auf einer EASI-Aufnahme (zwei Fenster) und drei PTB-XL-Records
(IDT und Kors) bitgleich zur Entwicklungsfassung.

## 0.1.1 (unveröffentlicht; in 0.2.0 enthalten)

- `compute_rsa_hf_power`: Einheit ln(ms²) statt ln(s²) (vorher Offset −13.82).
- `_local_stat` (Frenet-Serret): Gleitkomma-Auslöschung bei konstantem Signal behoben (Signal vor den Präfixsummen zentriert).
- `theta_QRS_T_svd_rcanon`: vorzeichen-kanonischer QRS-T-Winkel (QRS-Achse auf den R-Peak-Vektor ausgerichtet).
- README: bekannte Einschränkungen ergänzt.

## 0.1.0 (2026-09-16)

Erste öffentliche Version.
