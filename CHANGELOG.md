# Changelog

## Unveröffentlicht

**Neu**
- `vcgsuite.hrv.respiration` (Einstieg `vcgsuite.estimate_resp_rate(df_rr, window)`): Atemfrequenz mit Suchbereich nach
  Herzfrequenz (HF/16 bis HF/2,5, weich gewichtet, Butterworth 2. Ordnung), Kombination von RR, Amplitude und Rotation per
  CCA gegen Sinus-Referenzen (Wert ρ1²·(ρ2² + 0,3²); Rotation ausgelassen, wenn θ bei ±180° springt), Bestätigung durch
  den jeweils anderen Schätzer (≤ 2/min, kein Mittelwert) und Prüfung gegen die Herzfrequenz (`hr_fits`, läuft immer).
  Aus der Desktop-App `ecg-breathing-app` übernommen, gleiche Rechenwege und Konstanten. Begründung, Belege (Simulation,
  LapSim-Aufnahme) und verworfene Alternativen: `docs/atemfrequenz.md`.
- Bestehende Funktionen (`EDR_CONFIG`, `extract_edr_signal`, `compute_rsa_coherence`) unverändert.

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
