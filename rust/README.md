# vcgcore

Optionaler Rust-Kern für vcgsuite: Schleifenmerkmale je Schlag (`loop_table`), globale Wellengrenzen (`qrs_t_bounds`, `p_bounds`) und das
gleitende Perzentil der R-Zacken-Suche (`rolling_quantile`). vcgsuite benutzt ihn, wenn er installiert ist, sonst rechnet Python. Python ist
die Referenz; `tests/test_table.py` vergleicht beide Wege.

```bash
pip install ./rust        # braucht Rust (https://rustup.rs)
```

Ein Wheel je Plattform genügt für alle Python-Versionen ab 3.10 (abi3).
