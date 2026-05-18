# `data/`

All inputs and derived panels for the hierarchical-collapse model. Full
provenance + SHA-256 hashes: see [`DATA_SOURCES.md`](DATA_SOURCES.md)
and [`MANIFEST.md`](MANIFEST.md).

---

## 1. Layout

```
data/
├── raw/                          # immutable upstream snapshots
│   ├── *.json                    # World Bank WDI + WGI indicators (NB 01, 13)
│   ├── IP.PAT.RESD.json          # WB resident patents (run_A2)
│   ├── SE.SEC.ENRR.json          # WB secondary enrolment (run_A2)
│   ├── SP.POP.TOTL.json          # WB population (run_A2)
│   ├── pwt1001.xlsx              # Penn World Table 10.01
│   ├── wid_all_data.zip          # WID full bulk (~854 MB)
│   ├── bis_totcredit.xlsx        # BIS total credit statistics
│   └── qog/qog_bas_ts.csv        # Quality of Government Basic (Jan 2024, ~19 MB)
├── tmp/                          # parked data for notebook 15
│   ├── markets/                  # yfinance per-ticker parquet (43 files; 3 delisted)
│   └── gdelt/                    # GDELT protest-volume timelines (5 files; rate-limited fetch incomplete)
├── processed/                    # notebook-derived structural panels
│   ├── state_panel.csv           # canonical (A, ε, H, κ, γ) panel — NB 02
│   ├── state_panel_debt.csv      # + debt indicators — NB 14
│   ├── state_panel_wid.csv       # WID-based A variant — NB 08
│   └── wid_A.csv                 # interim WID extraction — NB 08
├── DATA_SOURCES.md               # full provenance, license, SHA-256
├── MANIFEST.md                   # auto-generated SHA index
└── README.md                     # this file
```

Outputs of analyses (CSV summaries, figures) live one level up at
`../output/` and are tracked separately — they are *not* under `data/`.

---

## 2. Sources

### Automatically fetched

| File(s) | Source | Triggered by | License |
|---|---|---|---|
| `raw/SI.POV.GINI.json`, `raw/GC.TAX.TOTL.GD.ZS.json`, `raw/SP.DYN.LE00.IN.json`, `raw/SP.DYN.IMRT.IN.json`, `raw/SH.STA.STNT.ZS.json`, `raw/NE.TRD.GNFS.ZS.json` | WB WDI REST: `api.worldbank.org/v2/country/all/indicator/{CODE}?format=json&per_page=20000&date=1960:2023` | NB 01 | CC BY 4.0 |
| `raw/CC.EST.json`, `raw/GE.EST.json` | WB WGI same API with `source=3`. (Short codes were retired upstream; we keep filenames for backward compatibility.) | NB 01 | CC BY 4.0 |
| `raw/pwt1001.xlsx` | `https://dataverse.nl/api/access/datafile/421302` | NB 01 | CC BY 4.0 |
| `raw/GC.DOD.TOTL.GD.ZS.json`, `raw/DT.DOD.DECT.GN.ZS.json`, `raw/DT.TDS.DECT.GN.ZS.json`, `raw/GC.XPN.INTP.RV.ZS.json`, `raw/BN.CAB.XOKA.GD.ZS.json`, `raw/FB.AST.NPER.ZS.json`, `raw/FS.AST.PRVT.GD.ZS.json` | WB WDI REST (debt subset) | NB 13 | CC BY 4.0 |
| `raw/bis_totcredit.xlsx` | `https://www.bis.org/statistics/totcredit/totcredit.xlsx` | NB 13 | BIS terms (research-only) |
| `raw/IP.PAT.RESD.json`, `raw/SE.SEC.ENRR.json`, `raw/SP.POP.TOTL.json` | WB WDI REST (Appendix A.2 proxy) | `scripts/run_A2_tech_evolution_gap.py` | CC BY 4.0 |
| `raw/wid_all_data.zip` (~854 MB) | `https://wid.world/bulk_download/wid_all_data.zip` | NB 08 | CC BY 4.0 (WID.world) |

### Manual download required

| File | Source | Used by |
|---|---|---|
| `raw/qog/qog_bas_ts.csv` (~19 MB) | <https://www.gu.se/en/quality-government/qog-data/data-downloads/basic-dataset> → "Time-Series CSV (jan24)" | `scripts/run_augment_drive_vdem.py`, `run_wave3_*`, `run_contagion_*`, `run_wave4_*`, `run_wave5b_*` |

Place the CSV at exactly `data/raw/qog/qog_bas_ts.csv`. Without it,
V-Dem γ-fill is skipped (γ coverage drops by ~5 400 rows; affects
USSR / YUG / CSK / IRN cases the most).

### Not ingested (404 / paywalled)

- **IMF Global Debt Database** — codes `GGXWDG_NGDP`, `HH_LS`, `PVD_LS`,
  `NFC_LS`, `CG_DEBT_GDP` returned 404 on datamapper export at last
  attempt. Not part of the current pipeline.
- **KOF Globalisation Index** — requires registration; not fetched.
  Pipeline substitutes `NE.TRD.GNFS.ZS / 200` for κ.

### Parked (`data/tmp/`)

Notebook 15 (`15_market_indices_precollapse.ipynb`) and its parquet
caches are parked since the 2026-05-17 reorganisation. The pre-fetcher
`scripts/fetch_market_data.py` is preserved and idempotent.

- **Yahoo Finance** (`tmp/markets/*.parquet`, 43 files) — daily Close
  for ~30 tickers (equity indices, FX vs USD, regional ETFs
  `EEM/EMB/ILF/RSX/GAF`, gold/oil futures, VIX). Known missing tickers:
  `GAF`, `^CASE30`, `^TUNINDEX` (delisted or not exposed via yfinance).
- **GDELT DOC 2.0** (`tmp/gdelt/*.parquet`, 5 files — incomplete) —
  `https://api.gdeltproject.org/api/v2/doc/doc?...&mode=timelinevolraw&format=json`.
  Strict rate-limit 1 req / 5 s; the host IP went into long cool-downs
  that made the fetch unreliable. Only post-2017 windows are valid anyway.

> **Wave 3 onwards reads from `tmp/markets/` automatically** —
> `scripts/run_wave3_historical_cases.py` and the contagion/DiD scripts
> probe both `data/raw/markets/` and `data/tmp/markets/`. The older
> `run_wave1_historical_cases.py` and `run_full_composite_with_debt.py`
> still look only in `raw/markets/` — symlink or move if you re-run
> them.

---

## 3. Derived panels (`processed/`)

| File | Producer | Rows × cols | Purpose |
|---|---|---|---|
| `state_panel.csv` | NB 02 | 16 689 × ~10 | Canonical `(iso3, year, A, eps, H, kappa, gamma)` panel for 260 countries × 1960–2023. Input to NB 03–07, 09, 12, and `scripts/run_A1*`, `run_A2`, etc. |
| `state_panel_wid.csv` | NB 08 | ~25 k × ~12 | Variant with `A = top1/(top1+bot50)` from WID. Used by NB 04d for the wider-distribution refit. |
| `wid_A.csv` | NB 08 | — | Intermediate WID extraction (per-country deciles before A construction). |
| `state_panel_debt.csv` | NB 14 | 16 689 × ~17 | Base panel + 7 debt indicators (`gov_debt`, `ext_debt`, `debt_service`, `interest_revenue`, `curr_account`, `npl`, `priv_credit`). **Canonical handover artefact for all `scripts/run_*.py` analyses.** |

---

## 4. Manual setup checklist

For a fresh clone:

1. **Containers up:**
   ```bash
   docker compose up -d
   ```
2. **Quality of Government CSV (manual, ~19 MB):**
   Download "Basic CSV TS (jan24)" from the QoG site and place at
   `data/raw/qog/qog_bas_ts.csv`.
3. **Penn World Table** — auto-fetched by NB 01. If the Dataverse mirror
   is offline, download `pwt1001.xlsx` manually from
   <https://www.rug.nl/ggdc/productivity/pwt/> and place at
   `data/raw/pwt1001.xlsx`.
4. **WID bulk** — auto-fetched by NB 08. ~854 MB; the first run takes
   minutes on a slow link. Skippable if you don't need NB 08 or 04d.
5. **First pipeline run:**
   ```bash
   # from the repo root
   bash scripts/_run_all.sh &
   tail -f run.log
   ```

Notebook 15 reactivation (optional):

1. Move `data/tmp/{markets,gdelt}` back under `data/raw/`.
2. Re-run `scripts/fetch_market_data.py` (idempotent; skips cached files).
3. Uncomment `notebooks/15_market_indices_precollapse.ipynb` from
   `scripts/_run_all.sh`'s `NBS` array.

GDELT may return persistent 429 until the host IP cools down; this can
take hours. Run from a different egress if blocked.

---

## 5. Verifying integrity

`MANIFEST.md` lists SHA-256 of every file under `raw/` and `processed/`.
Regenerate after a refresh:

```bash
# from the repo root
(cd data/raw && find . -type f -not -path "*/.*" -exec sha256sum {} \;) > data/MANIFEST.md.tmp
```

A differing SHA-256 on a re-fetched file means the upstream dataset was
revised; document the change in `DATA_SOURCES.md` before overwriting.

---

## 6. Refreshing data

Re-running NB 01 or NB 13 with cleared caches will re-fetch and update
`MANIFEST.md`. WB sometimes silently revises historical data points
(e.g. Gini back-revisions); check the manifest diff after a refresh.

If a refresh changes downstream results materially, note it in the
current paper draft (`hypothesis/v3/paper.tex`) and re-verify the
numerical claims in §5 Results against the regenerated `output/`
CSVs.

---

## 7. Pointers

- One-liner pipeline / install: `INSTALL.md` at the repo root
- Notebook usage: `notebooks/README.md`
- Standalone scripts and follow-up analyses: `scripts/README.md`
- Full provenance: `data/DATA_SOURCES.md`
- File-level hashes: `data/MANIFEST.md`
- Current paper draft: `hypothesis/v3/paper.tex` / `paper.pdf`
