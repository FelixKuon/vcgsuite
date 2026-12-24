# vcgsuite

Python-Bibliothek zur EKG/VCG-Signalverarbeitung: 12-Kanal- und EASI-EKG-Aufnahmen
werden zu Vektorkardiogrammen (VCG) transformiert, R-Zacken werden erkannt, eine
Atemsurrogat (ECG-derived respiration) wird extrahiert, Beat-Landmarken werden
mittels eines Frenet-Serret-Ansatzes auf der 3D-VCG-Trajektorie annotiert,
P-/QRS-/T-Loop-Features werden berechnet, und HRV-Kennwerte werden bestimmt.

Dieses Repository ist der Umbau einer Sammlung von Jupyter-Notebook-Skripten in
ein installierbares, testbares Python-Paket.

<p align="center">
  <img src="examples/notebooks/img/multibeat_hero.png" alt="Neun übereinandergelegte VCG-Loops einer 10-Sekunden-EKG-Aufnahme" width="600">
</p>

<p align="center"><em>Neun Herzschläge derselben Aufnahme, automatisch erkannt und übereinandergelegt — siehe <a href="examples/notebooks/00_showcase.ipynb"><code>00_showcase.ipynb</code></a> (läuft ohne eigene Daten, LUDB-Beispiel liegt bei).</em></p>

> **Wichtig:** Bis Version 0.4.0 hatten die Matrizen für die VCG-Transformation falsche Vorzeichen (12 Kanäle und EASI). Mit 0.5.0 korrigiert,
> Ergebnisse sind nicht vergleichbar, siehe [CHANGELOG](CHANGELOG.md).

## Installation

```bash
pip install -e ".[zapline,viz,dev]"
```

- `rust` — Rechenkern `vcgcore`: Merkmale je Schlag (`loop_table`), globale Wellengrenzen und R-Zacken-Schwelle deutlich schneller, dieselben
  Werte bis auf Rundung. Ohne ihn rechnet Python. Ab 0.5.0 von PyPI: `pip install "vcgsuite[rust,zapline]"`; aus dem Quelltext:
  `pip install ./rust` (braucht Rust).
- `zapline` — meegkit für die Netzfrequenz-Entfernung (ZapLine), die `load_and_process`, `filter_pipeline` und
  `filter_pipeline_dual` standardmäßig ausführen (`use_zapline=True`). Ohne dieses Extra dort `use_zapline=False`
  setzen; alles andere (FIR-Filter, VCG-Transformation, Annotation, Merkmale, HRV) braucht meegkit nicht. Seit 0.3.0
  optional, weil meegkit scikit-learn, pyriemann, statsmodels und matplotlib nachlädt.
- `viz` — Plotly für die Visualisierungsmodule (`vcgsuite.viz`)
- `dev` — pytest für die Test-Suite

Läuft mit Python 3.10 bis 3.14, numpy 1.26 bis 2.x, pandas 2.2 bis 3.x und scipy ab 1.13, unter Windows, macOS und
Linux (CI-Matrix in `.github/workflows/tests.yml`). `import vcgsuite` lädt weder meegkit noch matplotlib oder plotly.

## Schnellstart

```python
import vcgsuite as ecg

df_analysis = ecg.load_and_process(
    "pfad/zur/aufnahme.txt",
    mode="easi",          # oder "12ch"
)

df_analysis, dt = ecg.compute_vcg_kinematics(df_analysis)
r_peak_times, _ = ecg.detect_r_peaks(df_analysis)
r_turn_times, _ = ecg.detect_r_turn(df_analysis, r_peak_times)

df_annotations = ecg.annotate_all_beats(df_analysis, r_peak_times, r_turn_times)
df_r = ecg.compute_beat_rotation(df_annotations, df_analysis)

# Atemfrequenz eines Fensters (Suchbereich nach Herzfrequenz, Kombination RR + Amplitude + Rotation)
df_rr = ecg.build_rr_dataframe(df_r)
resp = ecg.estimate_resp_rate(df_rr, window=(60, 120))
print(resp.rpm, resp.used, resp.agree, resp.hr_ok)   # siehe docs/atemfrequenz.md
```

## Modulübersicht

| Modul | Inhalt |
|---|---|
| `vcgsuite.io` | Laden von EASI- und 12-Kanal-Rohdaten (`load_easi`, `load_ecg12`) |
| `vcgsuite.preprocessing` | ZapLine (Netzfrequenz) + FIR-Filterpipeline; Zwei-Signal-Filter (`filter_pipeline_dual`: Annotation 1.5 Hz, Geometrie 0.5 Hz) |
| `vcgsuite.transform` | EASI→Frank-XYZ und 12-Kanal→Frank-XYZ (IDT/KORS/QLSV/PLSV) |
| `vcgsuite.pipeline` | Ende-zu-Ende-Orchestrator (`load_and_process`) |
| `vcgsuite.kinematics` | Frenet-Serret-Kinematik (Geschwindigkeit, Krümmung, Torsion) |
| `vcgsuite.detection` | R-Peak- und R-Turn-Detektion |
| `vcgsuite.annotation` | Hierarchische Beat-Landmark-Annotation; optional globale, rotationsinvariante Wellengrenzen Q3/T3/M3 (`add_global_boundaries`) |
| `vcgsuite.beats` | Beat-zu-Beat-Rotation, komplexe Amplitude, VLS |
| `vcgsuite.features.loop` | P-/QRS-/T-Loop-Geometrie-Features + Merge; Grundlinie D (`baseline_d`, `geometry_frame`); zeitaufgelöste VCG-Merkmale `VM_*` (`compute_vcg_morph_features`) und `VD_*` (`compute_vcg_dir_features`) |
| `vcgsuite.evaluation` | Auswertung von Wellengrenzen gegen Mehrableitungs-Referenzen (je Ableitung, nächste Ableitung, globale Grenze, Trivial-Detektor) |
| `vcgsuite.hrv` | RR-Aufbereitung, HRV-Kennwerte, EDR-Extraktion; Atemfrequenz mit Suchbereich nach Herzfrequenz und Kombination der EDR-Signale (`estimate_resp_rate`) |
| `vcgsuite.viz` | Plotly-Visualisierungen (getrennt von der Berechnungslogik) |

## Beispiel-Notebooks

In `examples/notebooks/`:

0. [`00_showcase.ipynb`](examples/notebooks/00_showcase.ipynb) — die Kurzversion:
   ein LUDB-Beispielrecord liegt bei, keine eigenen Daten nötig, läuft in
   Sekunden durch. R-Peak-Erkennung, Beat-Annotation, 3D-VCG-Trajektorie,
   Multi-Beat-Overlay, HRV — in wenigen Zellen.
1. [`01_load_filter_annotate_visualize.ipynb`](examples/notebooks/01_load_filter_annotate_visualize.ipynb) — ausführlicher, gegen eine eigene Aufnahme (`sample_data/`, lokal, nicht versioniert): Laden, Filtern, VCG-Transformation, Kinematik, R-Peak-Erkennung, Beat-Annotation, 2D-/3D-Visualisierung
2. [`02_feature_extraction.ipynb`](examples/notebooks/02_feature_extraction.ipynb) — P-/QRS-/T-Loop-Features, HRV-Kennwerte, EDR

Zum Ausführen: `pip install -e ".[zapline,viz,notebooks]"`, dann
`jupyter lab examples/notebooks/`. Pfad zur Beispieldatei ggf. in der
jeweils ersten Code-Zelle anpassen.

## Wissenschaftliche Validierung

[`notebooks/ludb_validation.ipynb`](notebooks/ludb_validation.ipynb) — Validierung
des Beat-Annotationsalgorithmus gegen die [LUDB](https://physionet.org/content/ludb/1.0.1/)
(PhysioNet), nach dem Evaluationsprotokoll aus Emrich et al., *"Physiology-Informed
ECG Delineation Based on Peak Prominence"* (150 ms Toleranzfenster, Se/PPV/F1,
Fehler-Statistik pro Wellentyp). Läuft schrittweise (Datenexploration →
Annotation-Parsing → Algorithmus-Integration → Metrik).

[`notebooks/ludb_tuning.ipynb`](notebooks/ludb_tuning.ipynb) — Retuning der
Fenster-/Feature-Strategien anhand der LUDB-Ground-Truth (record-level
Train/Test-Split + 5-fach-CV; deterministisches Tuning + RF-Hybrid je Marker),
baut auf der Baseline aus `ludb_validation.ipynb` auf. Enthält außerdem zwei
Analysen dazu, ob ein Teil der P-/T-Wellen-Schwäche auf Lead-zu-Lead-
Uneinigkeit in der LUDB-Ground-Truth selbst zurückgeht statt auf den
Algorithmus (gepoolte Konsens-GT-Bewertung, Lead-Spread-vs-Detektionsfehler-
Korrelation) — eine offene, noch nicht abschließend geklärte Hypothese, hier
als Zwischenstand dokumentiert.

Zum Ausführen: `pip install -e ".[zapline,viz,notebooks,validation]"` — die
`validation`-Gruppe installiert `wfdb` (PhysioNet-Rohdaten), `scikit-learn`/
`joblib` (RF-Hybrid-Teil). Erwartet die LUDB-Rohdaten lokal unter
`<Projektordner>/lobachevsky-university-electrocardiography-database-1.0.1/`
(wie `sample_data/` nicht versioniert), gemeinsame Hilfsfunktionen in
[`notebooks/ludb_common.py`](notebooks/ludb_common.py).

## Ausführliche Dokumentation

- [`docs/vcg_analysis_pipeline.md`](docs/vcg_analysis_pipeline.md) — Laden, Filtern, VCG-Transformation
- [`docs/vcg_beat_annotation.md`](docs/vcg_beat_annotation.md) — Frenet-Serret-Beat-Annotation, Fenstergrenzen
- [`docs/global_delineation.md`](docs/global_delineation.md) — globale Wellengrenzen Q3/T3/M3: Prinzip und Validierung
- [`docs/atemfrequenz.md`](docs/atemfrequenz.md) — Atemfrequenz: Suchbereich nach Herzfrequenz, Kombination (CCA), Bestätigung, Prüfung — mit Begründung und Belegen
- [`CHANGELOG.md`](CHANGELOG.md) — Änderungen je Version

## Lange Aufnahmen (24-Stunden-EKG)

```python
from vcgsuite import LongRecording

rec = LongRecording.from_file("holter.txt", mode="easi", fs=250)
beats = rec.analyze(workers=3)          # beats.annotations, beats.rotation, beats.table: eine Zeile je Schlag
df = rec.window(3600, 3660)             # Signalausschnitt wie df_analysis
```

Gerechnet wird in Blöcken mit Rand; im Speicher bleiben nur die Tabellen, das Rohsignal liegt in einer temporären Datei. 24 h EASI brauchen etwa
eine Minute und 1,5 GB. Einzelheiten und was sich gegenüber der Rechnung am Stück unterscheidet: `vcgsuite.long`.

## Herkunft & bekannte Einschränkungen

Dieses Paket wurde aus einer Sammlung von Notebook-Export-Skripten migriert.
Dabei wurden mehrere Probleme des Originals behoben (siehe Kommentare in den
jeweiligen Modulen für Details): dreifach duplizierte Loop-Feature-Helfer
wurden zu einer Version konsolidiert, mehrere leicht unterschiedliche
SavGol-Glättungs-Wrapper wurden zu `vcgsuite.signal_utils.savgol_smooth`
vereinheitlicht, eine im Code fehlende `gaussian_filter1d`-Import wurde
ergänzt, hartcodierte personenbezogene Dateipfade wurden durch Funktions-
parameter ersetzt, und die verwaiste `WINDOWS_LOCAL`-Konstante wurde durch
die tatsächlich verwendeten `HIERARCHICAL_WINDOWS` ersetzt.

Bekannte, bewusst nicht aufgelöste Einschränkungen:

- `theta_P_QRS` (P-Loop) und `theta_QRS_P` (QRS-Loop) sind in der Praxis
  bit-identisch, beruhen aber auf SVD-Hauptachsen mit **beliebigem Vorzeichen**
  und springen deshalb je Beat zwischen θ und 180°−θ; ebenso `theta_QRS_T_svd`.
  Für den QRS-T-Winkel gibt es die vorzeichen-kanonisierte Spalte
  `theta_QRS_T_svd_rcanon` (QRS-Achse auf den R-Peak-Vektor ausgerichtet).
- Die P-Wellen-Grenzen der hierarchischen Annotation liegen systematisch zu spät
  (P_peak-Suchfenster R−145…R−95 ms; auf LUDB P_on im Median ~50 ms zu spät,
  PR-Segment ~0 ms). P-Merkmale und Grundlinien, die von P_on abhängen, mit
  Vorsicht verwenden.
- **Seit 0.2.0 zwei Signale:** die Annotation läuft weiter auf dem früheren
  Hochpass (1.5 Hz, 201 Taps; `ANNOTATION_HP`), weil der T-Beginn bei 0.5 Hz auf
  LUDB nicht nichtunterlegen war; Winkel, Flächen und Grundlinien laufen auf
  0.5 Hz mit an die Abtastrate angepasster Kernlänge (4 s). `load_and_process`
  liefert dafür `X/Y/Z` (Annotation) und `Xg/Yg/Zg` (Geometrie);
  `geometry_frame` tauscht die Geometriesignale ein. Wer die Zahlen von 0.1.x
  reproduzieren will, setzt `hp_cutoff=1.5, hp_taps=201`.
- Das T-Ende der hierarchischen Annotation (`t_T_off`) liegt auf LUDB im Mittel
  ~100 ms zu spät; für QT und T-Ende die globale Grenze T3
  (`add_global_boundaries`) verwenden. Für den QRS-T-Winkel ist `theta_QT_D`
  (Grundlinie D) die validierte Größe; `theta_QT_deg` und `theta_QT_tp` sind
  verzerrt bzw. überholt (Grundlinie in der P-Welle).
- `VM_*`/`VD_*` (Präfixe der zeitaufgelösten VCG-Merkmale) hängen an der
  Grundlinie D; ohne gültiges Fenster (z. B. bei hoher Herzfrequenz) bleiben
  die Spalten NaN.
- Bei 250 Hz liegen 10, 30 und 50 ms genau auf halben Abtastpunkten (2,5 / 7,5 / 12,5); gerundet wird zur geraden Zahl (2 / 8 / 12). Bis
  0.4.0 hing das vom Rundungsfehler der Zeitachse ab, siehe CHANGELOG 0.5.0.
- `compute_rsa_hf_power` lieferte bis Version 0.1.0 ln(s²) statt ln(ms²)
  (Offset −13.82); behoben.

## Tests

```bash
pip install -e ".[dev,zapline]"
pytest
```

`tests/test_regression.py` vergleicht die Zahlen der ganzen Kette (Filter, Kinematik, R-Zacken, Annotation,
globale Grenzen, Loop-, Zyklus- und VCG-Merkmale, HRV, EDR) mit gespeicherten Referenzwerten
(`tests/data/regression_reference.json`, erzeugt mit 0.2.0) auf LUDB-Record 157 aus `examples/data` und einem
synthetischen EASI-Signal; er läuft daher auch in CI. Eine gewollte Änderung der Zahlen schreibt die Referenz mit
`python tests/test_regression.py --write` neu und wird im CHANGELOG begründet.

Ein Teil der Tests ist ein echter End-to-End-Durchlauf (Laden → Filtern →
VCG-Transformation → Kinematik → R-Peak-Erkennung → Annotation → Loop-Features
→ HRV) auf einer realen EASI-Beispielaufnahme. Diese Rohdaten sind **nicht**
Teil des Repositories (personenbezogene Gesundheitsdaten) und müssen lokal
unter `<Projektordner>/sample_data/` abgelegt werden — ist die Datei nicht
vorhanden, werden die betroffenen Tests automatisch übersprungen (z. B. in
CI/auf GitHub). Reine Unit-Tests (z. B. `test_utils.py`) laufen immer, auch
ohne Beispieldaten.

## Zitieren

Siehe `CITATION.cff`. Für eine dauerhafte, versionsgebundene DOI empfiehlt
sich eine Verknüpfung des GitHub-Repos mit Zenodo bei jedem Release.

## Lizenz

MIT — siehe `LICENSE`.
