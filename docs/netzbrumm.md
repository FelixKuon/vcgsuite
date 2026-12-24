# Netzbrumm-Entfernung: Untersuchung und Verfahren

Stand: 2026-12-24. **Standard ist unverändert ZapLine** (`use_zapline=True`); ob `remove_mains` Standard wird, ist noch offen.
Vergleich neu rechnen: `python tools/netzbrumm_vergleich.py`.

![QRS mit und ohne ZapLine, Fehler am Anfang, schlechtester Fall je Verfahren](netzbrumm.png)

## Kurzfassung

- ZapLine verbiegt bei 3 Kanälen den QRS um 25 bis 58 µV RMS (schlechteste Person), auch ganz ohne Brummen (25 bis 32 µV).
- `remove_mains` (Sinus je Kanal abziehen, aus ruhigen Abschnitten geschätzt) bleibt in jeder geprüften Lage bei höchstens 2 µV.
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
| ZapLine (heute) | 32 | 58 | 5,0 | 31 |
| ZapLine nur bei Brummen | 0 | 58 | 5,0 | 31 |
| ZapLine-plus (vereinfacht) | 0 | 58 | 5,1 | 31 |
| ZapLine mit mittigem Mittel | 12 | 24 | 1,9 | 31 |
| Kerbfilter | 1,3 | 23 | 0,7 | 18 |
| Levkov | 2,1 | 39 | 2,1 | 30 |
| **`remove_mains`** | **0,8** | **1,8** | **0,7** | **2,0** |

Tiefpass mit 41 statt 21 Taps bei 500 Hz: in der Mitte 0,7 statt 7,4 µV Restbrummen, der Randfehler bleibt (41 µV). Er würde außerdem alle Zahlen
bei 500 Hz ändern und die Prüfung der Wellengrenzen an LUDB hinfällig machen, daher nicht empfohlen.

| | erfüllt? | `remove_mains` |
|---|---|---|
| K1 | **knapp nicht** | 0,8 µV RMS; Maximum 7,5 µV statt 5, in der letzten Sekunde eines echten EKG (dort möglicherweise echtes Restbrummen) |
| K2 | ja | höchstens 1,9 µV |
| K3 | ja | höchstens 2,0 µV |
| K4 | ja | höchstens 0,8 µV schlechter als nur Tiefpass |
| K5 | **teilweise** | R-Zacke 0 ms, \|R\| 0,01 %, Rotation unter 0,01°, Atemfrequenz gleich. 250 Hz: Wellengrenzen und QRS-T-Winkel erfüllt. 500 Hz: T_on/T_off bis 23 ms, P_on bis 19 ms, QRS-T-Winkel bis 1,6° |
| K6 | ja | unter 0,000001 µV; Rand 11,1 s (`mains_margin`) |
| K7 | ja | 24 h, 3 Kanäle: 14,5 s auf einem Kern, rund 10 MB zusätzlich zum Ergebnis |

**Zu K5 bei 500 Hz.** Der Abzug nimmt auch den 50-Hz-Anteil des Rauschens weg, und die Marken aus den Ableitungen reagieren darauf. Gemessen am
selben EKG **ohne** Rauschen werden sie dadurch weder besser noch schlechter (T_off im Mittel 11,9 statt 12,2 ms daneben, T_on 10,2 statt 9,9). Mit 200 µV Brummen: T_off
11,9 ms mit `remove_mains`, 16,6 mit ZapLine, 20,8 nur mit Tiefpass; P_on 2,5, 10,4 und 9,6 ms.

**ZapLine und die Zielgrößen** (3 Kanäle, 250 Hz, ohne Brummen, 95. Perzentil je Aufnahme, Median und Maximum über 5 Personen): R-Zacke 4 / 4 ms, \|R\| 2 / 17 %,
Richtung des R-Vektors 4 / 7°, Rotation 0,9 / 2,4°, QRS-Dauer 16 / 44 ms. Die Atemfrequenz blieb gleich; die simulierte Atmung ist allerdings
deutlich, schwache Atmung ist nicht geprüft.

## Grenzen

- Echte Daten: nur zwei Aufnahmen zu je 10 s, kein echtes CardioSecur-Signal, kein echtes Brummen (es ist immer zugesetzt). Vorher prüfen: LUDB,
  PTB-XL und MIT-BIH Noise Stress.
- ZapLine-plus und Levkov sind vereinfachte Nachbauten.
- Die Einstellungen (0,3 s, zwei Durchgänge) sind an vier eigenen simulierten Personen gewählt, nicht an den Testpersonen.
- Die Netzfrequenz muss stimmen (`fline=60` in 60-Hz-Ländern).

## ZapLine ohne meegkit

`preprocessing.mains.zapline_dss` rechnet dasselbe wie `meegkit.dss.dss_line` 0.2.0, Abweichung höchstens 1e-12 der Signalstreuung. Zwei Eigenheiten
des Originals sind nachgebildet: Es teilt zwei Kovarianzen durch n − 1 und n und zieht deshalb um den Faktor (n − 1)/n zu wenig ab, und
eine Harmonische genau auf der Nyquist-Frequenz (50 Hz bei 500 Hz Abtastrate) wird unsymmetrisch gewichtet.
