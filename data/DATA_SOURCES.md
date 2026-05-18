# Data Sources — Provenance & Integrity

Initial capture 2026-05-16; extended 2026-05-17 (Appendix A.2 proxies +
QoG manual ingest). All files cached locally in `data/raw/`. SHA-256
hashes pinned for reproducibility. If a re-fetch yields a different
hash, the upstream dataset has been revised; record the change in
`MANIFEST.md` and note it in the relevant paper-draft section before
overwriting (current draft: `hypothesis/v3/paper.tex`).

---

## World Bank — World Development Indicators (WDI)

API base: `https://api.worldbank.org/v2/country/all/indicator/{CODE}?format=json&per_page=20000&date=1960:2023`
License: CC BY 4.0 (World Bank Open Data).
Triggered by: notebook 01 (`01_data_ingest.ipynb`).

| File | Indicator code | Description | Role | Size (B) | SHA-256 |
|---|---|---|---|---:|---|
| `SI.POV.GINI.json` | `SI.POV.GINI` | Gini index | A (asymmetry) | 3 619 082 | `b4ad42c52ec38b8504c64c64598cd2c4fe74e751192c1421032aff46cc4e0376` |
| `GC.TAX.TOTL.GD.ZS.json` | `GC.TAX.TOTL.GD.ZS` | Tax revenue (% of GDP) | ε fallback proxy | 3 992 269 | `316ec8fdd22147c47760fbc0e1340a45a5ec2a017e527ddf1a66903194168784` |
| `SP.DYN.LE00.IN.json` | `SP.DYN.LE00.IN` | Life expectancy at birth, total (years) | H component | 4 261 043 | `0d50bbe4edf263fc2a7a62715ccdb9177ec0c2971a33a5a35f0bf31db5321583` |
| `SP.DYN.IMRT.IN.json` | `SP.DYN.IMRT.IN` | Infant mortality (per 1 000 live births) | H component | 4 295 210 | `4a2588b3c1e1dca0a825feb18d446ac38746dc58e32120a2b909380ea6a07af8` |
| `SH.STA.STNT.ZS.json` | `SH.STA.STNT.ZS` | Prevalence of stunting, under-5 (%) | H component | 4 555 424 | `96294d3cddc0c92a518a33bb15f938db81a0b006f873a76882d469784d3d2b97` |
| `NE.TRD.GNFS.ZS.json` | `NE.TRD.GNFS.ZS` | Trade (% of GDP) | κ (external competition proxy) | 3 900 177 | `6fd3aa73cb4d55de6b716b12c29e358d8df267d319f92314b9ec6424b4c48a3e` |

---

## World Bank — Worldwide Governance Indicators (WGI, source 3)

API: `https://api.worldbank.org/v2/country/all/indicator/{CODE}?format=json&per_page=30000&date=1996:2023&source=3`
The historical short codes `CC.EST` / `GE.EST` (source 1) were retired
by the World Bank and now return *Indicator not found*. The current
codes are prefixed `GOV_WGI_` and live in source 3. Cached locally
under the short filename for backward compatibility with downstream
notebooks.

| File | Upstream code | Description | Role | Size (B) | SHA-256 |
|---|---|---|---|---:|---|
| `CC.EST.json` | `GOV_WGI_CC.EST` | Control of Corruption — estimate (−2.5…+2.5) | γ (top-tier inefficiency) | 1 483 052 | `6a81f83b882958a8e515ba8213ab2829965678b86f33c5e481382bf42d529d6f` |
| `GE.EST.json` | `GOV_WGI_GE.EST` | Government Effectiveness — estimate (−2.5…+2.5) | γ alternative | 1 498 976 | `8825e9f11963ee4730e77961807b08f976f0842579f1ce40bd35f367d1dfa056` |

---

## Penn World Table 10.01

Source: Groningen Growth and Development Centre, University of Groningen.
Citation: Feenstra, Inklaar & Timmer (2015), *The Next Generation of the Penn
World Table*, American Economic Review, 105(10), 3150–3182.
License: CC BY 4.0.
Direct download (Dataverse, no auth): `https://dataverse.nl/api/access/datafile/421302`
Landing page: `https://www.rug.nl/ggdc/productivity/pwt/`

| File | Dataverse file ID | Sheet/columns used | Role | Size (B) | SHA-256 |
|---|---|---|---|---:|---|
| `pwt1001.xlsx` | 354095 | sheet `Data`, columns `countrycode, year, labsh` | ε primary proxy (ε = 1 − labsh) | 6 551 843 | `bf2b66c5fd8b465870eeab8bbfa3a57e73253a3236a933286259efbbb5fb67a2` |

---

## World Inequality Database — full bulk download

Source: <https://wid.world/> (bulk export, "All data" zip).
License: WID public data terms (academic / non-commercial reuse).
Citation: Alvaredo, Chancel, Piketty, Saez, Zucman, World Inequality
Database (WID.world).
May 2026 snapshot held locally under `data/raw/`.

| File | Description | Role | Size (B) | SHA-256 |
|---|---|---|---|---:|
| `wid_all_data.zip` | Full WID country-year-variable CSV bundle | A primary (top 1%, bottom 50% income/wealth shares); ε alt (capital share) | 853 923 419 | `9b00c7dad9fa41e64a7b77fc926e984aee18c0a9090e37b30dde4219ed603a01` |

---

## Debt indicators — notebook 13/14

Downloaded 2026-05-16. Used by `14_trajectory_with_debt.ipynb` and all
`scripts/run_*.py` LOCO composites.

### World Bank WDI (debt subset)

API: `https://api.worldbank.org/v2/country/all/indicator/{CODE}?format=json&per_page=20000&date=1960:2023`

| File | Code | Description | SHA-256 |
|---|---|---|---|
| `GC.DOD.TOTL.GD.ZS.json` | `GC.DOD.TOTL.GD.ZS` | Central govt debt, total (% of GDP) | `6e66a75d0ca5b3c00338a563f9dc4e40159fe71deab88ac6ac99a2937d1bc9b6` |
| `DT.DOD.DECT.GN.ZS.json` | `DT.DOD.DECT.GN.ZS` | External debt stocks (% of GNI) | `8c8d5935218ae23249b8666495ab238b44f763d17b01912f1fb0807cb93d86cc` |
| `DT.TDS.DECT.GN.ZS.json` | `DT.TDS.DECT.GN.ZS` | Total debt service (% of GNI) | `4405c9b3dabf351cd057fd9f213015699c3f881d6fc192af6ed5fc5692f3020e` |
| `GC.XPN.INTP.RV.ZS.json` | `GC.XPN.INTP.RV.ZS` | Interest payments (% of revenue) | `f4038eb87711a79fadec92845f21851998b41b81b56beccdac574c72064079ff` |
| `BN.CAB.XOKA.GD.ZS.json` | `BN.CAB.XOKA.GD.ZS` | Current account balance (% of GDP) | `f325e9454f05d0d2c25ceeb7e1a177554db156d3475dad9f7fa9158ff1817f78` |
| `FB.AST.NPER.ZS.json` | `FB.AST.NPER.ZS` | Bank nonperforming loans (% of total) | `c473a8ced3c48b5097509e9b5285c7e457c42bb016ebf03b9933b732e433d63d` |
| `FS.AST.PRVT.GD.ZS.json` | `FS.AST.PRVT.GD.ZS` | Domestic credit to private sector (% of GDP) | `f78c25d533dc2c419dcebb5bb155bb1d5ab14d8dad2a940e9bfeafdc0da7ae76` |

### IMF Global Debt Database (datamapper bulk export)

URL pattern: `https://www.imf.org/external/datamapper/export/{CODE}.csv`

| File | Code | Status |
|---|---|---|
| MISSING | `GGXWDG_NGDP` | failed_http_404 |
| MISSING | `HH_LS` | failed_http_404 |
| MISSING | `PVD_LS` | failed_http_404 |
| MISSING | `NFC_LS` | failed_http_404 |
| MISSING | `CG_DEBT_GDP` | failed_http_404 |

### BIS Total Credit Statistics

URL: `https://www.bis.org/statistics/totcredit/totcredit.xlsx`

| File | Description | Size (B) | SHA-256 |
|---|---|---:|---|
| `bis_totcredit.xlsx` | BIS Total Credit Statistics | 1 691 336 | `3d7b72795c1136439c5f388f84a09d0ac564d3875a37f1a1591766424d87d087` |

License: BIS terms (research / non-commercial reuse).

---

## Appendix A.2 — technology vs evolution proxy (added 2026-05-17)

Added by `scripts/run_A2_tech_evolution_gap.py` to test whether
`v_T = Δ log(patents per capita)` outpacing `v_E = Δ secondary enrolment`
predicts `ΔA` at 5- and 10-year horizons. Falsified in this
operationalisation (p ∈ {0.59, 0.90}); see draft §A.2.

API: `https://api.worldbank.org/v2/country/all/indicator/{CODE}?format=json&per_page=20000&date=1960:2023`
License: CC BY 4.0 (World Bank Open Data).

| File | Code | Description | Role | Size (B) | SHA-256 |
|---|---|---|---|---:|---|
| `IP.PAT.RESD.json` | `IP.PAT.RESD` | Patent applications, residents | v_T proxy | 3 581 584 | `bd203b1e753b416c9be17800c06dbe795d4527e5684d63e51b07ce39247e1a94` |
| `SE.SEC.ENRR.json` | `SE.SEC.ENRR` | School enrolment, secondary (% gross) | v_E proxy | 3 819 065 | `35216132b729ba062d297551f5309e055d38aab06186635b98f231b3b6c4192c` |
| `SP.POP.TOTL.json` | `SP.POP.TOTL` | Population, total | per-capita denominator | 3 420 461 | `aa5f4a0789420b544c1ee15251cc8b42a68ebaf66eb060fc13c46b738932a35f` |

---

## Quality of Government — Basic Time-Series (manual ingest)

Source: <https://www.gu.se/en/quality-government/qog-data/data-downloads/basic-dataset>
Citation: Teorell, J. et al. (2024), *The Quality of Government Basic
Dataset*, version Jan-2024, University of Gothenburg, QoG Institute.
License: redistribution permitted with attribution; underlying
indicators retain their respective licenses (V-Dem, Polity, etc.).

Place the file at exactly `data/raw/qog/qog_bas_ts.csv`. Used by:

- `scripts/run_augment_drive_vdem.py` — V-Dem `vdem_corr` fills γ pre-1996
- `scripts/run_wave3_historical_cases.py` — same γ_fill on extended cases
- `scripts/run_contagion_event_study.py`, `scripts/run_wave4_network_did.py`,
  `scripts/run_wave5b_global_contagion_robust.py` — uses `ht_region`
  (Hadenius–Teorell 1–10) for regional peer selection and
  `vdem_corr` for γ_fill.

| File | Description | Columns used | Size (B) | SHA-256 |
|---|---|---|---:|---|
| `qog/qog_bas_ts.csv` | QoG Basic Dataset — Time-Series (Jan 2024) | `ccodealp`, `year`, `vdem_corr`, `vdem_libdem`, `vdem_polyarchy`, `p_polity2`, `ht_region` | 19 371 193 | `e455eb5d23ea27c9fc6250c09ab9fc6782a910570854ccf1882ec5a62d1c8a6d` |

---

## Parked (notebook 15, 2026-05-17 reorganisation)

Pre-fetched via `scripts/fetch_market_data.py`. Notebook 15 is currently
**excluded** from `_run_all.sh`; cached files live under `data/tmp/`.

- **Yahoo Finance** (`tmp/markets/*.parquet`, 43 files) — daily Close
  for ~30 tickers (equity indices, FX vs USD, regional ETFs, gold/oil
  futures, VIX). Known missing tickers: `GAF`, `^CASE30`, `^TUNINDEX`.
  Hashes not pinned (refreshed on each fetcher run).
- **GDELT DOC 2.0** (`tmp/gdelt/*.parquet`, 5 files — incomplete) —
  rate-limit (1 req / 5 s) led to long IP cool-downs; coverage limited
  to post-2017 windows. Hashes not pinned.

To reactivate: move `tmp/{markets,gdelt}` back under `raw/` and re-run
`scripts/fetch_market_data.py` (idempotent).

---

## Not yet ingested (documented gaps)

| Variable | Intended source | Status | Workaround in current pipeline |
|---|---|---|---|
| κ (composite globalisation) | KOF Globalisation Index (KOF ETH Zürich) | Not fetched (registration required) | Using WB `NE.TRD.GNFS.ZS` (trade %GDP), normalized by /200 |
| Pre-1991 USSR (notebook 07) | — | World Bank panel starts after 1991 for the Russian Federation | NB 07 falls back to RUS post-1991 with an explicit gap note; Wave 3 (`run_wave3_historical_cases.py`) uses RUS as the USSR_1991 proxy |
| Bilateral trade matrix (Wave 5 follow-up) | IMF Direction of Trade Statistics (DOTS) bulk | Not fetched | Trade-partner peer set proposal; current contagion analyses use HT-region as proxy |
| ACLED protest events | ACLED API (registration + key required) | Not fetched | GDELT timelinevolraw fallback, currently parked |

---

## How to verify integrity

Regenerate the full hash list and diff against `MANIFEST.md`:

```bash
# from the repo root
(cd data/raw && find . -type f -not -path "*/.*" -exec sha256sum {} \;) | sort
```

Or per file:

```bash
sha256sum data/raw/SI.POV.GINI.json
# expect: b4ad42c52ec38b8504c64c64598cd2c4fe74e751192c1421032aff46cc4e0376
```

A differing hash on a re-fetched file means the upstream dataset was
revised. Update `MANIFEST.md` and note the change in the current
paper draft before overwriting.
