# vcgcore

Optionaler Rechenkern (Rust) für [vcgsuite](https://github.com/FelixKuon/vcgsuite): Schleifenmerkmale je Schlag (`loop_table`), globale
Wellengrenzen (`qrs_t_bounds`, `p_bounds`) und das gleitende Perzentil der R-Zacken-Suche (`rolling_quantile`).

```bash
pip install "vcgsuite[rust]"
```

vcgsuite benutzt den Kern von selbst, wenn die Version genau passt, sonst rechnet Python. Python ist die Referenz;
`tests/test_table.py` in vcgsuite vergleicht beide Wege. Für sich allein ist das Paket nicht gedacht.

Aus dem Quelltext bauen (braucht [Rust](https://rustup.rs)): `pip install ./rust`. Ein Paket je Plattform gilt für alle
Python-Versionen ab 3.10 (abi3).
