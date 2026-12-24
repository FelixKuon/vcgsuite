# Netzbrumm-Entfernung: Untersuchung und Verfahren

Stand: 2026-12-24. **Seit 0.5.0 ist `remove_mains` Standard** (`remove_hum=True`), ZapLine rechnet ohne meegkit und
bleibt wählbar (`remove_hum="zapline"`). „Heute“ und „Standard“ zu
ZapLine meinen unten den Stand bis 0.4.0.
Vergleich neu rechnen: `python tools/netzbrumm_vergleich.py`.

![QRS mit und ohne ZapLine, Fehler am Anfang, schlechtester Fall je Verfahren](netzbrumm.png)

## Kurzfassung

- ZapLine verbiegt bei 3 Kanälen den QRS um 25 bis 58 µV RMS (schlechteste Person), auch ganz ohne Brummen (25 bis 32 µV).
- `remove_mains` (Sinus je Kanal abziehen, aus ruhigen Abschnitten geschätzt) liegt auf echtem EASI (150 Ausschnitte zu 1 min, 15 Aufnahmen) unter 2 µV, bei LUDB (200 Aufnahmen zu 10 s) im
  Median bei 0,3 µV, im schlechtesten Fall bei 4,5 µV. ZapLine auf denselben EASI-Daten: Median 32 µV, schlechtester Fall 309 µV.
- Gar nichts zu tun reicht mitten in der Aufnahme bei 250 Hz (unter 1 µV), nicht aber am Rand und nicht bei 500 Hz.

## Kriterien (vor dem Vergleich der Verfahren festgelegt)

Gemessen wird immer **nach** dem Standardfilter (Hochpass 0,5 Hz, Tiefpass 37,5 Hz), gegen das ebenso gefilterte Signal ohne Brummen. Denn
nur das kommt in den Merkmalen an. QRS = ±50 ms um die Zacke.

| | Kriterium | Grenze |
|---|---|---|
| K1 | Unschädlich: Fehler ohne jedes Brummen | QRS ≤ 1 µV RMS, Maximum ≤ 5 µV |
| K2 | Wirksam: Brummen bis 200 µV Amplitude, gleichmäßig, 49,9 bis 50,1 Hz (bzw. 60 Hz) | QRS und Rest je ≤ 2 µV RMS |
| K3 | Robust: schwankende Amplitude, Sprung durch Elektrodenbewegung | QRS und Rest je ≤ 5 µV RMS |
| K4 | Nie schlechter als gar nichts zu tun (nur Tiefpass) | höchstens 1 µV RMS schlechter, in jeder Lage |
| K5 | Zielgrößen gegen das Signal ohne Brummen, je Schlag, 95. Perzentil | R-Zacke und Wellengrenzen ≤ 1 Abtastwert, \|R\| ≤ 1 %, Rotation und QRS-T-Winkel ≤ 1°, Atemfrequenz ≤ 0,2/min |
| K6 | Blockweise = am Stück, begrenzter Speicher | Abweichung ≤ 0,001 µV, Rand ≤ 30 s |
| K7 | Ohne meegkit, schnell | 24 h, 3 Kanäle, 250 Hz in unter 1 min |

Lagen: ohne Brummen; 10, 50, 200 µV; gleiche und je Kanal verschiedene Phase; Amplitude langsam schwankend; 49,9 und 50,1 Hz; wandernde
Frequenz; Oberwellen; Sprung der Brummstärke; 60 Hz. Je 3 und 8 Kanäle, 250 und 500 Hz. Bei mehreren Personen zählt der schlechteste Fall.

## Was ZapLine macht und warum es bei EKG schadet

1. **Zerlegung.** x = gleitendes Mittel über eine Netzperiode + Rest. Das Mittel läuft nach (kausal), dadurch steckt im Rest nicht nur das
   Brummen, sondern auch viel EKG: bei 10 Hz 49 %, bei 20 Hz 87 % der Amplitude (mittiges Mittel: 6 % und 24 %).
2. **Räumliche Komponente.** Aus dem Rest wird die Kanalmischung mit dem größten 50-Hz-Anteil gesucht und **vollständig** entfernt, also in allen
   Frequenzen und zu jeder Zeit. Zeigt der QRS auch nur teilweise in diese Richtung, geht dieser Teil verloren.
3. **Kanalzahl.** Das EKG füllt rund 3 Dimensionen. Bei 3 Kanälen gibt es keine freie Richtung für das Brummen. Fehler im QRS (Median, simuliert, 50 µV
   Brummen): 3 Kanäle 34 µV, 4 Kanäle 15 µV, 6 und 8 Kanäle 1 µV, 12 Kanäle 0,6 µV. Echte EKGs mit 8 Kanälen: 3 bis 31 µV, sie sind
   nicht streng dreidimensional und das Brummen hat je Kanal eine eigene Phase (zwei Dimensionen, entfernt wird eine).
4. **Richtung des Brummens.** 3 Kanäle, 50 µV: parallel zum QRS 230 bis 380 µV Fehler, senkrecht dazu 10 bis 25 µV.
5. **Brummstärke.** Kaum Einfluss: Ab etwa 10 µV liegt die Richtung fest, mehr Brummen macht es nicht schlechter, weniger nicht besser.
6. **Abtastrate.** Für ZapLine selbst fast egal. Sie bestimmt, was der Tiefpass übrig lässt (50 Hz: 0,6 % bei 250 Hz, 6 % bei 500 Hz).

**Rand der Aufnahme.** Der Hochpass setzt das Signal am Rand mit dem ersten Einzelwert fort. Liegt dort gerade ein Brumm-Maximum, entsteht ein
Ausschlag über rund 2 s: bei 200 µV Brummen 80 µV RMS in der ersten Sekunde. Deshalb lohnt es sich auch bei 250 Hz, das Brummen vorher abzuziehen.

## `remove_mains`

Je Kanal und Harmonische ein Sinus mit gleitender Stärke und Phase (gewichtete kleinste Quadrate, rund ±0,3 s, zweimal). Das Gewicht ist im
QRS und bei Bewegungsstörungen fast null; dort gilt das Brummen der ruhigen Umgebung. Stärke, Phase und kleine Frequenzabweichungen
verfolgt es damit von selbst. Eine Erkennung, ob Brummen da ist, braucht es nicht: Ohne Brummen wird fast nichts abgezogen.

## Ergebnis

Schlechteste von 8 Personen (6 simuliert, LUDB 157, ein weiteres öffentliches 12-Kanal-EKG), ganze Aufnahme mit Rand, µV RMS, 250 und 500 Hz:

| Verfahren | 3 Kan., ohne Brummen | 3 Kan., alle Lagen | 8 Kan., ohne Brummen | 8 Kan., alle Lagen |
|---|---|---|---|---|
| nur Tiefpass | 0 | 42 | 0 | 31 |
| ZapLine (bis 0.4.0) | 32 | 58 | 5,0 | 31 |
| ZapLine nur bei Brummen | 0 | 58 | 5,0 | 31 |
| ZapLine-plus (vereinfacht) | 0 | 58 | 5,1 | 31 |
| ZapLine mit mittigem Mittel | 12 | 24 | 1,9 | 31 |
| Kerbfilter | 1,3 | 23 | 0,7 | 18 |
| Levkov | 2,1 | 39 | 2,1 | 30 |
| **`remove_mains`** | **0,8** | **2,1** | **0,7** | **2,3** |

Tiefpass mit 41 statt 21 Taps bei 500 Hz: in der Mitte 0,7 statt 7,4 µV Restbrummen, der Randfehler bleibt (41 µV). Er würde außerdem alle Zahlen
bei 500 Hz ändern und die Prüfung der Wellengrenzen an LUDB hinfällig machen, daher nicht empfohlen.

| | erfüllt? | `remove_mains` |
|---|---|---|
| K1 | **am Rand nicht** | Mitte der Aufnahme: alle 200 LUDB-Aufnahmen erfüllt (höchstens 0,4 µV RMS, Maximum 2,3 µV). Mit Rand: 94 % unter 1 µV RMS, schlechteste 3,8 µV; Maximum bei 62 % unter 5 µV, höchstens 30 µV |
| K2 | **knapp nicht** | höchstens 2,3 µV (50,1 Hz, 10-s-Aufnahme mit Rand), LUDB schlechteste 3,8 µV |
| K3 | ja | höchstens 4,5 µV (LUDB, Sprung) |
| K4 | **am Rand nicht** | mit Brummen stets besser als nur Tiefpass oder gleich; ohne Brummen bei LUDB bis 3,8 µV schlechter |
| K5 | **teilweise** | R-Zacke 0 ms, \|R\| 0,01 %, Rotation unter 0,01°, Atemfrequenz gleich. 250 Hz: Wellengrenzen und QRS-T-Winkel erfüllt. 500 Hz: T_on/T_off bis 23 ms, P_on bis 19 ms, QRS-T-Winkel bis 1,6° |
| K6 | ja | unter 0,000001 µV; Rand 11,1 s (`mains_margin`) |
| K7 | ja | 24 h, 3 Kanäle: 14,5 s auf einem Kern, rund 10 MB zusätzlich zum Ergebnis |

**Zum Rand.** Die Ausreißer sind Aufnahmen mit kräftigem Muskelzittern und ohne Brummen. Am Anfang und Ende gibt es Daten nur von einer Seite, der
Abzug nimmt dort einen Teil des Zitterns mit, und der Hochpass verstärkt das (siehe oben). Betroffen sind die ersten und letzten 2 s.

## Echte Daten

Fehler nach dem Standardfilter gegen das gefilterte Original, das Größere aus QRS und Rest, µV RMS, Median / 95. Perzentil / Maximum:

| Daten | Lage | nur Tiefpass | ZapLine | `remove_mains` |
|---|---|---|---|---|
| EASI, 250 Hz, 150 × 1 min | echtes 60-Hz-Brummen | Maßstab | 32 / 71 / 309 | 0 / 0,01 / 0,02 |
| | + 200 µV, 50 Hz | 0,7 / 0,8 / 0,8 | 40 / 124 / 162 | 0,02 / 0,04 / 0,08 |
| | + Sprung | 0,8 / 1,5 / 2,0 | 42 / 141 / 238 | 0,7 / 1,4 / 1,9 |
| LUDB, 3 Kanäle, 500 Hz, 200 × 10 s | ohne | 0 | 30 / 102 / 180 | 0,3 / 1,4 / 3,8 |
| | + 200 µV | 25 / 38 / 46 | 23 / 54 / 106 | 0,3 / 1,4 / 3,8 |
| LUDB, 8 Kanäle, 500 Hz, 200 × 10 s | ohne | 0 | 6 / 19 / 92 | 0,3 / 1,4 / 3,7 |
| | + 200 µV | 22 / 33 / 43 | 14 / 25 / 32 | 0,3 / 1,4 / 3,7 |

EASI: Long-Term ST Database (PhysioNet), alle 15 Aufnahmen mit EASI-Ableitungen, je 10 Ausschnitte über den Tag verteilt, ohne je 4 s Rand. Bei 250 Hz
dämpft der Tiefpass 60 Hz auf 0,0002 %, deshalb ist hier das nur gefilterte Original selbst der Maßstab. Das echte Brummen lag meist bei 2 bis 5 µV, höchstens
bei 54 µV; nach `remove_mains` ragt es nicht mehr über die Nachbarfrequenzen hinaus. LUDB: ganze Aufnahme mit Rand, eigenes Brummen vorher als fester
Sinus abgezogen (Median 0,5 µV); die 3 Kanäle sind aus den 8 umgerechnet.

### Zielgrößen an echtem EASI

75 Ausschnitte zu 1 min aus denselben 15 Aufnahmen, Abweichung je Schlag vom Ergebnis des nur gefilterten Originals. Je Ausschnitt das 95. Perzentil der
Schläge, davon Median / 95. Perzentil über die Ausschnitte. Gerechnet mit der Fensterkorrektur aus `claude/speicher-24h` (d6e8a87).

| Größe | ZapLine, echtes Brummen | nur Tiefpass, + 200 µV | ZapLine, + 200 µV | `remove_mains`, + 200 µV |
|---|---|---|---|---|
| R-Zacke, ms | 4 / 20 | 0 / 4 | 4 / 25 | 0 / 0 |
| P-Beginn, ms | 29 / 62 | 22 / 30 | 31 / 66 | 0 / 0,7 |
| T-Ende, ms | 72 / 117 | 50 / 95 | 69 / 115 | 0 / 2 |
| QRS-Dauer, ms | 22 / 44 | 11 / 21 | 25 / 48 | 0 / 0,6 |
| \|R\|, % | 7 / 80 | 0,1 / 6 | 8 / 59 | 0 / 0,01 |
| Richtung des R-Vektors, ° | 7 / 139 | 0,1 / 17 | 9 / 154 | 0 / 0 |
| Rotation, ° | 4 / 156 | 0,05 / 7 | 5 / 166 | 0 / 0 |
| QRS-T-Winkel, ° | 44 / 138 | 22 / 110 | 56 / 141 | 0,01 / 0,8 |
| Atemfrequenz, 1/min (ein Wert je Ausschnitt) | 0,25 / 12 | 0 / 6 | 0,5 / 12 | 0 / 0 |

`remove_mains` am echten Brummen allein: überall 0 (T-Ende nach T3 höchstens 0,06 ms). Damit ist K5 bei 250 Hz auch an echten Daten erfüllt. Der Vergleich
bei 500 Hz unten wurde mit der Fensterkorrektur an 5 der 6 Personen wiederholt: gleiche Aussage, Mittelwerte um höchstens 3 ms anders.

**Zu K5 bei 500 Hz.** Der Abzug nimmt auch den 50-Hz-Anteil des Rauschens weg, und die Marken aus den Ableitungen reagieren darauf. Gemessen am
selben EKG **ohne** Rauschen werden sie dadurch weder besser noch schlechter (T_off im Mittel 11,9 statt 12,2 ms daneben, T_on 10,2 statt 9,9). Mit 200 µV Brummen: T_off
11,9 ms mit `remove_mains`, 16,6 mit ZapLine, 20,8 nur mit Tiefpass; P_on 2,5, 10,4 und 9,6 ms.

**ZapLine und die Zielgrößen** (3 Kanäle, 250 Hz, ohne Brummen, 95. Perzentil je Aufnahme, Median und Maximum über 5 Personen): R-Zacke 4 / 4 ms, \|R\| 2 / 17 %,
Richtung des R-Vektors 4 / 7°, Rotation 0,9 / 2,4°, QRS-Dauer 16 / 44 ms. Die Atemfrequenz blieb bei der deutlichen simulierten Atmung
gleich, an echten Daten nicht (siehe oben).

## Wellengrenzen gegen LUDB

Alle 200 LUDB-Aufnahmen (500 Hz, Marken von Kardiologen in II, V2 und V5, Toleranz ±75 ms), Kette sonst gleich. F1 in %, Differenz `remove_mains` minus ZapLine
mit 95-%-Bereich (Bootstrap über die Aufnahmen). „EASI“: dieselben Aufnahmen vor der Brumm-Entfernung auf 3 EASI-Kanäle umgerechnet.

| Marke | 8 Kanäle: ZapLine | `remove_mains` | Differenz | EASI: ZapLine | `remove_mains` | Differenz |
|---|---|---|---|---|---|---|
| P_on | 71,2 | 71,0 | −0,2 (−1,0 bis 0,7) | 70,9 | 70,9 | 0,0 (−1,5 bis 1,5) |
| P_peak | 66,0 | 65,9 | −0,1 (−0,4 bis 0,2) | 66,7 | 65,9 | −0,8 (−2,0 bis 0,1) |
| P_off | 76,3 | 76,1 | −0,2 (−0,7 bis 0,3) | 75,9 | 76,1 | 0,2 (−0,8 bis 1,1) |
| QRS_on | 98,5 | 98,3 | −0,2 (−0,7 bis 0,1) | 98,5 | 98,3 | −0,2 (−0,7 bis 0,2) |
| R_peak | 99,0 | 98,9 | 0,0 (−0,4 bis 0,3) | 99,1 | 98,9 | −0,2 (−0,6 bis 0,3) |
| QRS_off | 98,8 | 98,3 | −0,5 (−1,1 bis 0,0) | 98,9 | 98,3 | **−0,6 (−1,3 bis −0,1)** |
| T_on | 81,2 | 80,8 | −0,4 (−1,3 bis 0,5) | 80,6 | 80,9 | 0,2 (−1,3 bis 1,7) |
| T_peak | 79,8 | 78,8 | −1,0 (−2,2 bis 0,1) | 78,9 | 78,8 | −0,1 (−1,7 bis 1,4) |
| T_off | 12,1 | 12,2 | 0,1 (−0,9 bis 1,2) | 12,2 | 12,2 | 0,0 (−1,2 bis 1,2) |

Die Wellengrenzen werden durch den Wechsel also **nicht besser**, im Mittel ist F1 minimal niedriger (höchstens 1 Prozentpunkt), nur bei QRS_off (EASI)
statistisch nachweisbar; dort liegen die gefundenen Marken dafür näher (Median des Fehlers 18 statt 22 ms). Ohne jede Brumm-Entfernung kommen fast dieselben
Werte heraus wie mit `remove_mains`. Der Grund für den Wechsel sind Amplituden, Winkel, Flächen und Rotation (siehe oben), nicht die Marken.
Die Fehlalarme zählen nur im Bereich, den die Annotierenden abdecken; die Zahlen sind deshalb nicht mit `notebooks/baseline_ludb_metrics.csv` vergleichbar.

## Grenzen

- Kein echtes CardioSecur-Signal geprüft; echtes Brummen nur bei EASI, 60 Hz und meist schwach. Die Zielgrößen (K5) sind bei 500 Hz nur simuliert geprüft.
- Die Randwerte werden seit der Prüfung an LUDB nicht mehr mitgeschätzt (dort aufgefallener Mangel); die LUDB-Zahlen sind mit dieser Korrektur gerechnet.
- ZapLine-plus und Levkov sind vereinfachte Nachbauten.
- Die Einstellungen (0,3 s, zwei Durchgänge) sind an vier eigenen simulierten Personen gewählt, nicht an den Testpersonen.
- Elektrode ab: Wo ein Kanal mindestens 0,2 s exakt konstant ist, wird nichts abgezogen (sonst bliebe am Rand der Nulllinie bis zu 60 µV Scheinbrummen).
- Die Netzfrequenz muss stimmen (`fline=60` in 60-Hz-Ländern).

## ZapLine ohne meegkit

`preprocessing.mains.zapline_dss` rechnet dasselbe wie `meegkit.dss.dss_line` 0.2.0, Abweichung höchstens 1e-12 der Signalstreuung. Zwei Eigenheiten
des Originals sind nachgebildet: Es teilt zwei Kovarianzen durch n − 1 und n und zieht deshalb um den Faktor (n − 1)/n zu wenig ab, und
eine Harmonische genau auf der Nyquist-Frequenz (50 Hz bei 500 Hz Abtastrate) wird unsymmetrisch gewichtet.
