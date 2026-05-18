# INSTALL

How to install dependencies and run the full pipeline (notebooks 01–14
plus 26 `scripts/run_*.py` follow-ups). All commands are relative to
the repo root.

**Verified end-to-end runtime (warm cache):**

| Stage | Wall time | Output |
|---|---|---|
| Notebooks 01–14 (`_run_all.sh`) | ~2 min | `run.log`, `data/processed/*.csv`, fresh PNGs |
| All 26 scripts (`_run_all_scripts.sh`) | ~4 min | `scripts.log`, ~50 CSVs + 5 paper PNGs |
| **Combined** | **~7 min** | 78 CSVs + 28 PNGs, 0 stale artefacts |

`run_wave5b_global_contagion_robust.py` dominates the scripts stage
(~2 min); the other 25 scripts together take ~2 min. The final
`run_paper_figures.py` regenerates the five PNGs included in the
paper from the latest CSVs.

---

## 1. Install dependencies

One command, host or container:

```bash
bash scripts/install_deps.sh
```

The script reads `requirements.txt` (pandas, numpy, scipy,
scikit-learn, matplotlib, statsmodels, pyarrow, requests, yfinance,
pycountry, openpyxl).

Behavior:

- **Host with PEP 668 Python (Debian/Ubuntu):** auto-creates `.venv/`
  in the repo root and installs there. Activate with
  `source .venv/bin/activate`.
- **Container / unmanaged Python:** installs into the active env.
- **Explicit venv:** `VENV=.venv bash scripts/install_deps.sh`.
- **Different interpreter:** `PY=python3.11 bash scripts/install_deps.sh`.
- **Extra pip args** are forwarded: `bash scripts/install_deps.sh --user`.

Quick check after install:

```bash
.venv/bin/python -c "import pandas, numpy, sklearn, statsmodels, yfinance; print('ok')"
```

---

## 2. Fetch input data

Most inputs are pulled automatically by notebook 01 / 13 (World Bank
JSONs are cached on first run). The following must be supplied manually
(see `data/DATA_SOURCES.md` for URLs):

| File | Source |
|---|---|
| `data/raw/pwt1001.xlsx` | Penn World Table 10.01 |
| `data/raw/wid_all_data.zip` | WID.world bulk export (~854 MB, NB 08) |
| `data/raw/qog/qog_bas_ts.csv` | Quality of Government Basic (Jan 2024) |
| `data/raw/markets/*.parquet` | yfinance — populated by `scripts/fetch_market_data.py` (needs internet) |
| `data/raw/gdelt/*.parquet` | GDELT 2.0 — populated by `scripts/fetch_market_data.py` (rate-limited) |

To pre-populate market + GDELT caches:

```bash
python3 scripts/fetch_market_data.py
```

Verify integrity against `data/MANIFEST.md`:

```bash
(cd data/raw && find . -type f -not -path "*/.*" -exec sha256sum {} \;) | sort
```

---

## 3. Run the notebook pipeline (NB 01–14)

```bash
bash scripts/_run_all.sh &
tail -f run.log
```

`_run_all.sh` invokes `jupyter nbconvert --to notebook --execute --inplace`
sequentially. Per-cell timeout 1500 s, per-notebook 1800 s. **Runtime
~2 min on warm cache**, ~30 min cold (notebook 08 downloads WID).
NB 15 is parked (needs live yfinance + GDELT); re-enable it by
uncommenting the line in the `NBS` array.

Run a single notebook:

```bash
jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=1500 \
    notebooks/09_collapse_warning_signals.ipynb
```

Interactive: `docker compose up -d` and open
`http://localhost:8888`.

---

## 4. Run the follow-up scripts (Wave 1–12, 26 scripts)

After NB 14 has produced `data/processed/state_panel_debt.csv` and
`output/collapse_warning_signals.csv`, run any standalone script
directly:

```bash
python3 scripts/run_wave3_historical_cases.py
python3 scripts/run_wave4_network_did.py
python3 scripts/run_wave5b_global_contagion_robust.py
# etc.
```

Run all of them in the recommended order via a single helper:

```bash
bash scripts/_run_all_scripts.sh &
tail -f scripts.log
```

**Runtime ~4 min** (wave5b ~2 min, the other 25 ~2 min combined).
Skips by default: `fetch_market_data.py`, `run_protest_standalone.py`
(both need internet), and the deprecated `run_wave5_global_contagion.py`.
Override with `INCLUDE_PARKED=1 bash scripts/_run_all_scripts.sh`.
The script auto-uses `.venv/bin/python` if present; override with `PY=...`.

Just the v2 chain manually:

```bash
python3 scripts/run_augment_drive_vdem.py            # Wave 2
python3 scripts/run_wave3_historical_cases.py        # Wave 3
python3 scripts/run_contagion_event_study.py         # Wave 3b
python3 scripts/run_wave4_network_did.py             # Wave 4
python3 scripts/run_wave5b_global_contagion_robust.py # Wave 5b
```

Each script logs to stdout with `flush=True`; redirect for long jobs:

```bash
python3 scripts/run_wave3_historical_cases.py > output/wave3.log 2>&1 &
```

---

## 5. Run everything (deps + notebooks + follow-ups)

One-liner — notebooks first (produce panels), then scripts (consume them):

```bash
bash scripts/install_deps.sh && \
    bash scripts/_run_all.sh && \
    bash scripts/_run_all_scripts.sh
```

Both runners auto-pick `.venv/bin/python` (resp. `.venv/bin/jupyter`)
if a venv was created by `install_deps.sh`. Logs land in `run.log`
(notebooks) and `scripts.log` (scripts).

End-to-end runtime on a warm cache: **~7 min** (2 min notebooks + 4 min
scripts, with `run_wave5b` dominating). Cold cache adds the WB / WID
downloads (~30 min for NB 08 alone).

Last verified run: notebooks 14/14 rc=0, scripts 26/26 rc=0, 0 stale
artefacts in `output/`.

To rebuild the paper after a fresh pipeline run:

```bash
cd hypothesis/v3 && latexmk -pdf paper.tex
```

Optional pre-step for the market layer:

```bash
python3 scripts/fetch_market_data.py   # needs internet
```

---

## 6. Troubleshooting

- **`ModuleNotFoundError`** — re-run `bash scripts/install_deps.sh`,
  and if a `.venv/` was created, activate it first.
- **`externally-managed-environment`** — expected on Debian/Ubuntu;
  the install script falls back to a local venv automatically.
- **No cached market parquets** — check `data/tmp/markets/` as well;
  scripts auto-discover both locations from Wave 3 onwards.
- **GDELT 429 / IP cool-down** — use a different egress or skip NB 15
  and `run_protest_standalone.py` (both depend on live GDELT).
- **NB 15 fails** — it requires live Yahoo + GDELT and is parked by
  default; see `data/README.md` for reactivation steps.

For deeper context: `notebooks/README.md` (per-notebook catalogue),
`scripts/README.md` (per-script catalogue), `data/README.md`
(data provenance).
