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
