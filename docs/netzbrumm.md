# Netzbrumm-Entfernung: Untersuchung und Verfahren

Stand: 2026-12-24, in Arbeit. Standard ist unverändert ZapLine (`use_zapline=True`).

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
