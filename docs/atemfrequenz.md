# Atemfrequenz aus dem EKG: Suchbereich nach Herzfrequenz, Kombination, Bestätigung

Modul `vcgsuite.hrv.respiration` (seit Dezember 2026). Dieses Dokument hält fest, **was** das Modul rechnet und vor
allem **warum** — mit den Belegen, mit denen jede Entscheidung getroffen wurde, und den Alternativen, die verworfen
wurden. Die Verfahren sind in der Desktop-App `ecg-breathing-app` entstanden und dort an Simulationen und einer echten
Aufnahme geprüft worden; hier stehen sie ohne App zur Verfügung, mit denselben Rechenwegen und Konstanten.

---

## Kurzfassung

```python
from vcgsuite import build_rr_dataframe, estimate_resp_rate
from vcgsuite.hrv import window_theta_wraps, compute_rsa_amplitude

df_rr = build_rr_dataframe(df_r)                      # Time, RR_interval, RR_derived, Rpeak_r, Rpeak_ca
w = (60.0, 120.0)                                     # Fenster in s
rot_ok = not window_theta_wraps(df_annotations, df_analysis, w)
r = estimate_resp_rate(df_rr, w, rotation=rot_ok)     # Standard: Kombination (CCA) mit Suchbereich nach HF

r.rpm               # Atemfrequenz [1/min]
r.used              # "cca" | "ridge" | "manual" (cca nicht möglich → ridge als Ersatz)
r.agree             # Ridge und Kombination ≤ 2/min auseinander → bestätigt
r.hr_bpm, r.hr_ok   # Herzfrequenz im Fenster, passt die Atemfrequenz dazu?
r.beats_per_breath  # Schläge je Atemzug
compute_rsa_amplitude(df_rr[(df_rr.Time >= w[0]) & (df_rr.Time <= w[1])], r.f_resp)
```

Vier Bausteine, jeder mit eigenem Grund:

| Baustein | Was | Warum (Kurzform) |
|---|---|---|
| **Suchbereich nach HF** | Atemfrequenz nur zwischen HF/16 und HF/2,5 suchen, weich gewichtet | Bei hoher HF ist die stärkste langsame Schwingung die Blutdruckwelle (~6/min), nicht die Atmung |
| **Kombination (CCA)** | RR, Amplitude und Rotation gemeinsam gegen Sinus/Cosinus je Kandidatenfrequenz | Die Atmung steckt in allen EDR-Signalen, das Rauschen nicht; trägt auch, wenn ein Signal schwach ist |
| **Bestätigung** | Ridge (ein Signal) und Kombination unabhängig; einig ≤ 2/min → „bestätigt“ | Zweiter Schätzer als Sicherheit, ohne die Werte zu vermischen |
| **Prüfung gegen HF** | Passt die verwendete Atemfrequenz zu 2,5–16 Schlägen je Atemzug? | Läuft immer, auch ohne Suchbereich und bei fest eingetragener Atemfrequenz |

---

## 1. Ausgangslage

Bis Version 0.1.0 sucht vcgsuite die Atemfrequenz als **Ridge** (Frequenz der größten Leistung je Zeitpunkt) im
Wavelet-Bild **eines** EDR-Signals (`hrv.analysis`: `EDR_CONFIG`, `_compute_cwt`) in einem **festen** Bereich
0,05–0,5 Hz (3–30/min). Das funktioniert in Ruhe gut. Es scheitert bei hoher Herzfrequenz:

- **Aufnahme aus der LapSim-Studie (UKE)**, Einkanal-EKG, HF 118–126/min, Atmung um 24/min. Der Ridge der
  QRS-Amplitude lag im festen Bereich im Median bei 20/min, zwischen 18 und 23/min springend (mittlere Sprünge
  2,4/min von Fenster zu Fenster); der Ridge des RR-Signals lag bei **6,8/min** — das ist die Blutdruckwelle
  (Mayer-Welle, ~0,1 Hz), nicht die Atmung. Die Aufnahme ist personenbezogen und liegt nur lokal, nicht im Repo.
- Rückmeldung des betreuenden Professors (Dezember 2026): **„Man sollte alle Parameter einbeziehen. Herzfrequenz von
  > 100 und Atemfrequenzen um 6/min passt nicht zusammen.“** Dazu die Frage, ob ein Filter, der sich an die mittlere
  Herzfrequenz anpasst (höhere Grenzfrequenz und/oder steilere Flanken), und eine Fusion von QRS-Amplitude und
  RR-Signal (z. B. per CCA) helfen.

Daraus die beiden Ziele: die Suche an die Herzfrequenz binden, und mehrere EDR-Signale gemeinsam auswerten.

### Warum bei hoher HF ausgerechnet 6/min herauskommt

- Die **respiratorische Sinusarrhythmie (RSA)** — die Atemmodulation der RR-Intervalle — wird bei hoher HF
  (Belastung, Sympathikus) klein. In der LapSim-Aufnahme nur wenige Millisekunden.
- Die **Blutdruckwelle** (Baroreflex, ~0,1 Hz) bleibt dagegen kräftig und steckt in RR und, schwächer, auch in der
  Amplitude. Sie wird so zur stärksten langsamen Schwingung.
- Ein Ridge im festen Bereich 3–30/min nimmt das Stärkste — also die Blutdruckwelle.

---

## 2. Suchbereich nach Herzfrequenz

### Grenzen: 2,5 bis 16 Schläge je Atemzug

`hr_resp_band(hr) = (HF / PRQ_MAX, HF / PRQ_MIN)` mit `PRQ_MIN = 2,5`, `PRQ_MAX = 16`.

| HF [1/min] | Suchbereich [1/min] | Suchbereich [Hz] |
|---|---|---|
| 60 | 3,75 – 24 | 0,06 – 0,40 |
| 70 | 4,4 – 28 | 0,07 – 0,47 |
| 90 | 5,6 – 36 | 0,09 – 0,60 |
| 120 | 7,5 – 48 | 0,125 – 0,80 |

- **Obergrenze HF/2,5:** Eine Schlagreihe tastet die Atmung einmal je Herzschlag ab. Sie kann höchstens HF/2
  abbilden (Nyquist); bei 2,5 bleibt Abstand zur Faltungsgrenze. Bei schneller Atmung unter Belastung (36/min bei HF
  110) muss der Bereich daher **nach oben** wachsen — der feste Bereich bis 30/min hätte sie nie gefunden.
- **Untergrenze HF/16:** Mehr als 16 Schläge je Atemzug ist physiologisch selten. Das ist die Aussage „HF > 100 und
  6/min passt nicht zusammen“: bei HF 120 wären 6/min 20 Schläge je Atemzug. In Ruhe bleibt langsame Atmung erlaubt
  (HF 70: ab 4,4/min, also auch die 6/min der langsamen, geführten Atmung).
- Das ist eine **Plausibilitätsannahme**, kein Naturgesetz. Deshalb weich gewichtet (nächster Abschnitt), abschaltbar
  (`hr_adaptive=False`) und zusätzlich als Prüfung ausgewiesen (Abschnitt 5).

### Weich statt hart: Butterworth 2. Ordnung

`hr_band_weight` gewichtet die Leistung je Frequenz mit |H(f)|⁴ eines Butterworth-Bandpasses 2. Ordnung mit diesen
Grenzen. |H|⁴, weil das der Wirkung eines vorwärts-rückwärts angewandten Filters (|H|²) auf die Leistung entspricht.
Der Ridge sucht im gewichteten Bild; das zurückgegebene `power` bleibt ungewichtet, damit eine Darstellung die
gedämpfte Blutdruckwelle weiterhin zeigt.

Die Frage nach **steileren Flanken** wurde ausdrücklich getestet — mit klarem Ergebnis: steilere Flanken machen aus
der Plausibilitätsgewichtung ein Verbot und verlieren echte Grenzfälle.

| Butterworth-Ordnung | Grenzfall HF 115 bei 6/min (knapp unter HF/16 = 7,2/min) | alle 9 Szenarien |
|---|---|---|
| **2 (gewählt)** | **100 %** | **91 %** |
| 4 | 40 % | 82 % |
| 8 | 2 % | 77 % |

(Simulation, Anteil der 60-s-Fenster mit Fehler ≤ 2/min, Ridge der Amplitude; Details in Abschnitt 7.)
Die **höhere Grenzfrequenz bei hoher HF** aus der Frage ist dagegen genau das, was der Suchbereich tut — er wandert
mit der HF, unten wie oben.

### Mitlaufende Herzfrequenz

`heart_rate_track`: HF(t) = 60 / gleitender **Median** der RR-Intervalle über 60 s, auf einem 1-s-Raster. Der Median,
weil einzelne Extrasystolen oder verpasste Schläge den Mittelwert verschieben würden; 60 s, weil der Suchbereich der
mittleren HF folgen soll, nicht jedem Schlag. Das Gewicht wird je Zeitpunkt aus der dortigen HF gerechnet (auf
0,5/min gerundet und zwischengespeichert), sodass ein Belastungsprotokoll mit steigender HF richtig behandelt wird.

### Wavelet-Bereich wird bei hoher HF erweitert

Der Wavelet-Bereich endet normalerweise bei 0,5 Hz (wie `hrv.analysis._compute_cwt`). Ab HF ≈ 75/min liegt HF/2,5
darüber. `resp_scalogram` erweitert den Bereich dann bis HF/2,5 (·1,1 Rand, höchstens `CWT_FMAX_CAP` = 1 Hz und
0,95 · Nyquist des 4-Hz-Rasters). Unterhalb von HF 75 bleibt alles wie bisher.

### Hochpass des RR-Signals: 0,05 Hz statt 0,15 Hz

`EDR_CONFIG` filtert `RR_derived` mit 0,15 Hz (Sympathikus-Anteil < 0,15 Hz entfernen) und sucht ab 0,225 Hz
(13,5/min). Für die Atemfrequenz ist das zu hoch: vorwärts-rückwärts angewandt bleibt bei 6/min (0,1 Hz) nur 31 % der
Amplitude übrig, und gesucht wird dort gar nicht. Langsame Atmung (< 9/min) ist aus dem RR-Signal damit nicht
bestimmbar. `respiration.EDR_HIGHPASS_HZ` nimmt für `RR_derived` 0,05 Hz (80 % bei 6/min); die Blutdruckwelle hält
nun der Suchbereich fern, nicht mehr der Hochpass. `EDR_CONFIG` und `extract_edr_signal` selbst sind **unverändert**
— bestehende Auswertungen rechnen wie zuvor.

---

## 3. Kombination mehrerer EDR-Signale (CCA)

### Idee

Die Atmung moduliert mehrere Größen des EKG gleichzeitig, jede mit eigener Stärke und eigener Phase:

| Signal | Spalte | Mechanismus |
|---|---|---|
| RR-Intervall | `RR_interval` | RSA (vagal), zur Atmung phasenverschoben |
| Amplitude | `Rpeak_r` (\|R\| des Herzvektors) bzw. `QRS_amp` (Einkanal) | Thoraximpedanz, Lage des Herzens zu den Elektroden |
| Rotation | `Rpeak_ca` (nur mit Herzvektor: EASI, 12 Kanäle) | Drehung der elektrischen Herzachse mit dem Zwerchfell |

Rauschen und Störungen sind in diesen Signalen weitgehend unabhängig, die Atmung nicht. Die kanonische
Korrelationsanalyse (CCA) sucht für jede Kandidatenfrequenz f die Linearkombination der Signale X und die Phase
(Kombination aus Y = [sin 2πft, cos 2πft]), die am stärksten korrelieren. Man muss Phasen und Gewichte der Signale
also **nicht kennen**. Das Vorgehen ist aus der SSVEP-Erkennung bekannt (Lin et al., *Frequency recognition based on
canonical correlation analysis for SSVEP-based BCIs*, IEEE Trans. Biomed. Eng. 53(12), 2006: EEG-Kanäle gegen
Sinus-Referenzen). Für EDR-Signale (RR, QRS-Amplitude, Rotation) ist uns eine solche Anwendung aus der Literatur
nicht bekannt.

### Wert je Kandidatenfrequenz: ρ1² · (ρ2² + 0,3²)

- **ρ1** (größte kanonische Korrelation) misst, wie gut die beste Kombination der Signale eine Sinusschwingung bei f
  erklärt; **ρ2** (zweite), ob die Schwingung in einer zweiten, unabhängigen Richtung steckt — also in mehr als einem
  Signal mit verschiedener Phase. Ein Gipfel, der nur in einem Signal sitzt (die Blutdruckwelle im RR), hat kleines
  ρ2 und gewinnt deshalb seltener.
- **Untergrenze 0,3 (`CCA_RHO2_FLOOR`)**: ohne sie wäre der Wert null, sobald die Atmung nur in einem Signal
  sichtbar ist. Mit ihr darf ein starkes Signal allein tragen.
- **Quadriert**: ρ² ist der erklärte Varianzanteil — das Gegenstück zur Leistung beim Ridge. Die erste Fassung
  ρ1 · (ρ2 + 0,3) war für zwei Signale gleich gut, wurde aber mit der **Rotation als drittem Signal** schlechter:
  mehr Signale heben die zufälligen Korrelationen im Rauschen, und im Grenzfall (wahre Atmung am Rand des
  Suchbereichs, also gedämpft) gewinnt dann ein Rauschgipfel im Inneren des Bereichs. Quadriert bleibt dieser
  Rauschboden niedrig (Zahlen in Abschnitt 7).
- Mit Suchbereich (`hr_adaptive`) wird der Wert mit demselben Gewicht `hr_band_weight` multipliziert. **Das ist
  nötig**: Die Blutdruckwelle steckt in RR und etwas in der Amplitude, ist also auch eine gemeinsame Komponente. Ohne
  Suchbereich fällt die CCA auf sie herein (Simulation 68 % statt 99,5 %, LapSim 7,0/min statt 23,8/min).

### Vorverarbeitung (`fusion_series`) und warum

| Schritt | Wert | Grund |
|---|---|---|
| RR-Sprünge auslassen | > 20 % vom gleitenden Median (11 Schläge) | Extrasystolen/verpasste Schläge erzeugen breitbandige Spitzen |
| kubisch auf festes Raster | 4 Hz | Schläge sind ungleichmäßig verteilt; CCA braucht gemeinsame Zeitpunkte |
| Hochpass | 0,03 Hz, Butterworth 2. Ordnung, vorwärts-rückwärts | Drift entfernen, Atmung ab 3/min unberührt |
| Vorlauf | 40 s vor und nach dem Fenster | Einschwingen des Filters liegt außerhalb des Fensters |
| Trend entfernen, z-Transformation | je Signal | gleiche Ausgangsgewichte, numerisch stabil |
| Mindestlänge | 20 s und 15 Schläge | darunter ist eine Frequenzauflösung von 0,25/min nicht sinnvoll |
| Kandidaten | 0,25/min Schritt, 3/min bis 30/min bzw. HF/2,5 | wie der Ridge-Bereich, mit Suchbereich nach oben erweitert |

Die CCA liefert **einen Wert je Fenster**, nicht zeitaufgelöst wie der Ridge — deshalb ersetzt sie den Ridge nicht,
sondern steht neben ihm (Abschnitt 4).

### Rotation nur ohne θ-Sprung

`Rpeak_ca` = |φ + iθ| mit θ = atan2(Y, X) des R-Vektors (`beats.rotation`). Liegt die Herzachse nahe −X, springt θ
mit der Atmung zwischen +180° und −180°. |θ| wird dann gleichgerichtet und schwingt mit der **doppelten**
Atemfrequenz. `window_theta_wraps` erkennt den Sprung im Fenster (Differenz zweier Schläge > 180°), und die Rotation
bleibt dann aus der Kombination draußen (`rotation=False`). Die quadrierte Wertung hält auch eine unerkannt
gefaltete Rotation aus (98,5 %), der Ausschluss ist trotzdem sauberer.

---

## 4. Bestätigung statt Mittelwert

Ridge (Wavelet, ein Signal, zeitaufgelöst) und Kombination (CCA, mehrere Signale, je Fenster) sind unabhängig
gerechnet. `choose_resp_rate`:

- `source="cca"` (Standard): die Kombination; ist sie im Fenster nicht möglich (zu kurz, kein Amplitudensignal), der
  Ridge als Ersatz (`used="ridge"`).
- `source="ridge"`: der Ridge des gewählten Signals (`channel`), ohne Ersatz.
- `source="manual"`: fest eingetragene Atemfrequenz (z. B. aus dem Protokoll).
- `agree`: Ridge und Kombination höchstens `AGREE_BPM` = 2/min auseinander → **bestätigt**.

Verwendet wird **immer der gewählte Schätzer**, kein Mittelwert. Begründung aus der Simulation (402 Fenster):

| | Anteil | Ridge richtig (± 2/min) | Kombination richtig |
|---|---|---|---|
| einig | 91 % | 100 % | 100 % |
| uneinig (36 Fenster) | 9 % | 8 % | 97 % |

Sind beide einig, bringt ein Mittel nichts (sie liegen ≤ 2/min auseinander). Sind sie uneinig, hat fast immer einer
klar recht, und ein Mittel läge zwischen Atmung und Blutdruckwelle — also bei keinem von beiden. Die Bestätigung ist
damit ein **Vertrauensmerkmal**, kein Rechenschritt. (Die App hatte zwischenzeitlich eine Einstellung „Automatisch“
mit Mittelwert; sie wurde auf Rückmeldung als verwirrend entfernt.)

---

## 5. Prüfung gegen die Herzfrequenz — immer

`hr_fits(rpm, hr)`: liegt die verwendete Atemfrequenz zwischen HF/16 und HF/2,5? Ergebnis in `RespRate.hr_ok`
(None, wenn ein Wert fehlt), dazu `beats_per_breath`.

Suchbereich und Prüfung sind bewusst getrennt:

- Der **Suchbereich lenkt** die Suche (und ist abschaltbar). Er ist der Grund, warum die richtige Frequenz gefunden
  wird.
- Die **Prüfung meldet** nur. Sie läuft auch, wenn der Suchbereich aus ist, beim Ridge und bei fest eingetragener
  Atemfrequenz. Beispiel: von Hand 5/min bei HF 120 → 24 Schläge je Atemzug → `hr_ok=False`.

So bleibt der Hinweis des Professors („passt nicht zusammen“) in jedem Fall sichtbar, ohne Messungen stillschweigend
zu verwerfen: Eine echte langsame, geführte Atmung bei erhöhter HF ist möglich und wird markiert, nicht verboten.

---

## 6. Ablauf von `estimate_resp_rate`

1. `edr_series`: Ridge-Signal (Voreinstellung: Amplitude, sonst `RR_derived`) kubisch auf 4 Hz, Hochpass je Kanal
   (`EDR_HIGHPASS_HZ`), vorwärts-rückwärts.
2. `heart_rate_track`: HF(t) auf demselben Raster.
3. `resp_scalogram`: Morlet-CWT (`cmor2.5-1.5`, 150 Skalen, wie `hrv.analysis`), Ridge im mit dem Suchbereich
   gewichteten Bild, Savitzky-Golay geglättet, 20 s Rand verworfen.
4. `window_ridge_rate`: Median des Ridge im Fenster.
5. `cca_resp_rate`: Kombination im Fenster mit der Median-HF des Fensters.
6. `choose_resp_rate`: Quelle, Bestätigung, Prüfung.

Alle Bausteine sind einzeln aufrufbar (z. B. eigenes Signal in `resp_scalogram`, eigene Kanalliste in
`cca_resp_rate(channels=...)`, die mit `RR_interval` beginnen muss).

---

## 7. Belege

### Simulation

Simulator auf Schlagebene (`tests/beat_sim.py`, identisch mit der App): RR = HF (driftend) + RSA + Blutdruckwelle +
HRV-Rauschen; Amplitude und Rotation mit eigener Atemphase, Rauschen und Drift. 9 Szenarien × 6 Durchläufe,
60-s-Fenster, Anteil der Fenster mit Fehler ≤ 2/min (Vergleichsskript der App: `tools/edr_vergleich.py`):

| Verfahren | LapSim-artig HF 120 | HF 120, Amp. verrauscht | HF 90, Amp. schwach | HF 110, 36/min | Grenzfall HF 115, 6/min | Mittel |
|---|---|---|---|---|---|---|
| Amplitude, fester Bereich (vcgsuite 0.1.0) | 12 | 2 | 26 | 0 | 100 | 51 |
| **Amplitude, Suchbereich nach HF** | 100 | 50 | 71 | 100 | 100 | **91** |
| Amplitude, Suchbereich, Ordnung 4 / 8 | 100 / 100 | 50 / 45 | 50 / 52 | 100 / 100 | 40 / 2 | 82 / 77 |
| RR, fester Bereich / Suchbereich | 0 / 10 | 0 / 10 | 71 / 100 | 0 / 0 | 100 / 100 | 52 / 58 |
| Spektrenprodukt Amp. × (RR + 1), Suchbereich | 100 | 98 | 98 | 98 | 100 | 99 |
| Kohärenz RR ↔ Amp., Suchbereich | 100 | 90 | 81 | 100 | 74 | 94 |
| CCA [RR, Amp.], ohne Suchbereich | 50 | 0 | 98 | 0 | 100 | 68 |
| **Kombination: CCA [RR, Amp.], Suchbereich** | 100 | 95 | 100 | 100 | 100 | **99,5** |
| **Kombination mit Rotation: CCA [RR, Amp., Rot.]** | 100 | 98 | 100 | 100 | 100 | **99,6** |

Genauer (± 1/min): Kombination 98,9 %, mit Rotation 98,8 %; Ridge der Amplitude mit Suchbereich 87,9 %.

**Rotation als drittes Signal** (3 Durchläufe), alte gegen quadrierte Wertung:

| Wertung | RR + Amp. | + Rotation gut | + Rotation verrauscht | + Rotation gefaltet | + Rotation ohne Atemsignal |
|---|---|---|---|---|---|
| ρ1 · (ρ2 + 0,3) | 98,5 | 94,5 | 90,0 | 88,6 | nicht gerechnet |
| **ρ1² · (ρ2² + 0,3²)** | **99,0** | **100** | **99,0** | **98,5** | **99,5** |

Am deutlichsten im Grenzfall HF 115 bei 6/min: Mit der alten Wertung fiel die Trefferquote durch die Rotation von 95 %
(RR + Amp.) auf 48 % (gute), 24 % (verrauschte) bzw. 0 % (gefaltete Rotation). Mit der quadrierten Wertung trifft
`test_rotation_in_combination_does_not_hurt` diesen Grenzfall mit guter, verrauschter und atemfreier Rotation.

### Echte Aufnahme (LapSim, lokal)

Einkanal-EKG, HF 118–126/min, 35 Fenster à 60 s:

| Verfahren | Median [1/min] | Spanne / Sprünge |
|---|---|---|
| Amplitude, fester Bereich | 20,2 | 18–23, Sprünge 2,4/min |
| Amplitude, Suchbereich nach HF | 23,4 | 22,5–24,1, Sprünge 0,7/min |
| RR bzw. CCA ohne Suchbereich | 6,8 bzw. 7,0 | Blutdruckwelle |
| **Kombination mit Suchbereich** | **23,8** | 23,0–25,1, Sprünge 1,2/min |
| Spektrenprodukt / Kohärenz | 23,9 / 24,0 | |

Ridge und Kombination waren in 74 % der Fenster einig. Auf dieser Aufnahme bringt die Kombination gegenüber dem
Suchbereich allein keinen weiteren Gewinn — sie hilft, wo die Amplitude schwach oder verrauscht ist (Simulation).

### Gleichheit mit der App

Die App (`ecg-breathing-app`, `core/edr.py`, `core/fusion.py`) und dieses Modul liefern auf simulierten Daten
dieselben Werte (36 Fälle: drei HF-Szenarien × Quellen × Fenster sowie drei ganze EASI-Durchläufe, einer mit
θ-Sprung; Atemfrequenz, Ridge, Kombination, Bestätigung, Prüfung und Kanäle identisch auf 6 Nachkommastellen). Die
App prüft das mit einem Vergleichstest, sobald sie eine vcgsuite-Version mit diesem Modul verwendet.

---

## 8. Verworfen — und warum

| Alternative | Warum nicht |
|---|---|
| Steilere Flanken (Ordnung 4/8), harter Schnitt | verlieren Grenzfälle (40 % / 2 % statt 100 %), siehe Abschnitt 2 |
| Hochpass 0,15 Hz für RR beibehalten | macht langsame Atmung im RR unsichtbar; die Blutdruckwelle hält jetzt der Suchbereich fern |
| Mittel aus Ridge und Kombination | bei Uneinigkeit läge es zwischen Atmung und Blutdruckwelle (Abschnitt 4) |
| Kombination ohne Suchbereich | Blutdruckwelle ist ebenfalls gemeinsam in RR und Amplitude (68 %; LapSim 7,0/min) |
| Spektrenprodukt Amp. × (RR + 1) | gleich gut wie die CCA, aber auf zwei Signale zugeschnitten, ohne Phase und ohne interpretierbares Maß; nur im Vergleichsskript der App |
| Kohärenz RR ↔ Amplitude | 94 %, schwächer bei schwacher Amplitude und im Grenzfall |
| CCA mit Zeitversatz (fusioniertes Signal), Fusion im Wavelet-Bild | kein Gewinn gegenüber der CCA je Fenster |
| Wertung ρ1 · (ρ2 + 0,3) | mit drittem Signal schlechter (Abschnitt 7) |
| Rotation trotz θ-Sprung | schwingt dann mit doppelter Atemfrequenz |

---

## 9. Grenzen und offene Punkte

- Die Grenzen 2,5–16 Schläge je Atemzug sind eine Plausibilitätsannahme. Langsame, geführte Atmung bei deutlich
  erhöhter HF (z. B. 6/min bei HF 110 = 18 Schläge je Atemzug) wird gedämpft; dann `hr_adaptive=False` setzen und auf
  `hr_ok` achten.
- Die Kombination ist nicht zeitaufgelöst (ein Wert je Fenster, mindestens 20 s). Für Verläufe innerhalb eines
  Fensters bleibt der Ridge.
- Die Parameter (Ordnung 2, Untergrenze 0,3, `AGREE_BPM` = 2/min) sind an Simulationen und einer echten Aufnahme
  gewählt. Noch zu prüfen an weiteren Aufnahmen: Wer hat in uneinigen Fenstern recht? Trägt die Rotation bei EASI?
  Sind Fenster mit `hr_ok=False` Messfehler oder echte Grenzfälle?
- `hrv.analysis` (`EDR_CONFIG`, `extract_edr_signal`, `compute_rsa_coherence`) ist unverändert; ob es künftig den
  Suchbereich nutzen soll, ist offen.

---

## 10. Funktionen

| Funktion | Zweck |
|---|---|
| `estimate_resp_rate(df_rr, window, source, channel, hr_adaptive, manual_rpm, rotation)` | alles in einem Aufruf → `RespRate` |
| `heart_rate_track(df_rr, t)` | HF(t) [1/min], gleitender Median 60 s |
| `hr_resp_band(hr)` | Suchbereich [Hz] (HF/16, HF/2,5) |
| `hr_band_weight(freqs, hr)` | Gewicht \|H\|⁴, Butterworth 2. Ordnung |
| `hr_fits(rpm, hr)` | Prüfung gegen die HF |
| `edr_series(df_rr, channel)` | EDR-Reihe auf 4 Hz mit Hochpass je Kanal |
| `resp_scalogram(t, signal, hr_bpm)` | Wavelet und Ridge, optional mit Suchbereich → `RespScalogram` |
| `window_ridge_rate(scalo, t0, t1)` | Median des Ridge im Fenster [Hz] |
| `cca_channels(columns, rotation)` | Signale der Kombination für diese Aufnahme |
| `cca_resp_rate(df_rr, window, hr_bpm, ...)` | Kombination (CCA) → `CcaResult` |
| `choose_resp_rate(source, ridge_rpm, cca, manual_rpm, hr_bpm)` | Wahl, Bestätigung, Prüfung → `RespRate` |
| `theta_wraps(theta)`, `window_theta_wraps(df_annotations, df_analysis, window)` | θ-Sprung bei ±180° erkennen |

Tests: `tests/test_respiration.py` (alle Szenarien dieses Dokuments mit simulierten Daten, keine Messdaten).
