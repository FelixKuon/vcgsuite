# Globale Delineation auf dem 3D-VCG (`vcgsuite.annotation.add_global_boundaries`)

**Prinzip.** Eine Wellengrenze ist der Zeitpunkt, an dem eine **blickwinkelunabhängige** Größe — der Abstand des Herzvektors von seiner lokalen
Grundlinie, ‖V(t) − b‖, oder seine Raumgeschwindigkeit ‖dV/dt‖ — eine Schwelle kreuzt oder per Tangente auf null zuläuft. Weil nur Beträge und
3D-Weglängen eingehen, verschiebt eine Drehung der Herzachse (Atmung, Elektrodenlage) keinen Zeitpunkt; gemessen wird die **globale** Grenze
(Beginn, wenn sich der Vektor als erstes bewegt; Ende, wenn er als letztes zur Ruhe kommt), nicht die Grenze in einer bestimmten Ableitung.

**Aufruf.** `df_beats = add_global_boundaries(df_beats, df_analysis)` nach `annotate_all_beats`; empfohlen auf dem 0.5-Hz-Geometriesignal
(`Xg/Yg/Zg`, Standard der Pipeline). Ergänzt Spalten, ändert keine bestehende.

| Punkt | Spalten | Größe | Regel | Parameter |
|---|---|---|---|---|
| P-Beginn/-Spitze/-Ende (M3) | `t_P_on_m3`, `t_P_peak_m3`, `t_P_off_m3` | ‖V − b‖, b = flachstes 35-ms-Fenster zwischen vorigem T-Ende und QRS-Beginn, 15-ms-Glättung | Spitze = höchstes inneres Maximum in [max(T_off_vorher + 20, Q_on − 250), Q_on − 35] ms; Grenzen = Schwelle f · Spitze oder erstes inneres Minimum | f = 0.10 |
| QRS-Beginn/-Ende (Q3) | `t_Q_on_q3`, `t_S_off_q3` | ‖dV/dt‖ (10-ms-Glättung), relativ zum Maximum in R ± 60 ms | Beginn: rückwärts ab R das Ende des ersten Abschnitts ≥ 6 ms unter g · Maximum; Ende: vorwärts der Beginn des ersten Abschnitts ≥ 8 ms unter g_off · Maximum | g = 0.03, g_off = 0.05 |
| T-Ende (T3) | `t_T_off_t3` | ‖V − b(t)‖ (20-ms-Glättung), b zwischen den PR-Grundlinien dieses und des nächsten Schlags interpoliert | Tangente am steilsten Punkt des absteigenden Schenkels (bis zum ersten inneren Minimum), Schnitt mit null | — |
| T-Beginn | (Bibliothek `t_T_on`) | — | eine Fassung nach demselben Prinzip hat ihre Prüfregel verfehlt | — |

**Validierung (LUDB, 500 Hz, Entwicklung gerade / Test ungerade IDs).**
T3: Vorab-Regel erfüllt (−11.9 ± 42.1 ms gegen das globale T-Ende, F1 92 %, QT-Streuung 8.5 ms). Q3: Präzision 2 ms (Bibliothek 10 ms),
rauschrobust; Regel nur am F1-Sicherheitsnetz verfehlt (2.5 % fehlende Beginne). M3: P-Beginn-Fehler 8 statt 47 ms; Regel 2/4; mit T3-Anker
98 % der P-Wellen gefunden; auf PTB-XL PR-AUC für AV-Block 1. Grades 0.75 → 0.85. Abstände zur globalen Grenze hängen an der Referenzregel
(Q3 0 bis −13 ms, T3 −4 bis −18 ms). Mit nur zwei Ableitungen paarabhängig. Parameter an LUDB (500 Hz, überwiegend
Sinusrhythmus) gewählt; andere Abtastraten und Rhythmen nicht validiert. Nicht gefunden = NaN, kein Rückfall auf die Bibliothek.

## M3 für die P-Merkmale verwenden

```python
from vcgsuite.annotation import add_global_boundaries, use_m3_p_wave
df_beats = add_global_boundaries(df_beats, df_analysis)
df_beats = use_m3_p_wave(df_beats)                            # M3 statt der festen Fenster
# df_beats = use_m3_p_wave(df_beats, require_confirmed=True)  # zusätzlich: P muss sich von Schlag zu Schlag wiederholen
```

`P_sim_m3` vergleicht den Abschnitt [Q_on − 250, Q_on − 35] ms jedes Schlags mit dem Median der übrigen Schläge (Kosinus-Ähnlichkeit in 3D,
mindestens vier Schläge). `P_confirmed_m3` heißt: M3 findet ein P **und** die Ähnlichkeit ist ≥ 0.5. Anteil der Schläge auf PTB-XL
(Folds 6–10, einmal ausgewertet, 95-%-Intervall über Aufnahmen):

| Gruppe | Aufnahmen | Standard | M3 | bestätigt |
|---|---|---|---|---|
| Sinusrhythmus | 400 | 98.7 % | 96.7 % | 92.4 % [91.3, 93.3] |
| AV-Block 1. Grades | 284 | 98.9 % | 91.1 % | 84.8 % [82.0, 87.4] |
| Vorhofflimmern | 400 | 99.1 % | 86.2 % | 28.7 % [26.3, 31.2] |
| Vorhofflattern | 19 | 97.5 % | 57.4 % | 48.2 % [32.8, 65.1] |

Vorab-Regel nicht erfüllt (AV-Block verlangte eine Untergrenze ≥ 83 %). Anders als M3 selbst ist die Ähnlichkeit nur annähernd drehinvariant.
