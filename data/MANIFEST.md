# Data Manifest

SHA-256 hashes of all immutable raw inputs under `data/raw/`. Verify
with `(cd data/raw && find . -type f -not -path "*/.*" -exec sha256sum {} \;) | sort`.

## World Bank — World Development Indicators (NB 01, NB 13)

| Code | Description | File | SHA-256 |
|---|---|---|---|
| SI.POV.GINI | Gini (A) | SI.POV.GINI.json | `b4ad42c52ec38b8504c64c64598cd2c4fe74e751192c1421032aff46cc4e0376` |
| GC.TAX.TOTL.GD.ZS | Tax/GDP (ε proxy) | GC.TAX.TOTL.GD.ZS.json | `316ec8fdd22147c47760fbc0e1340a45a5ec2a017e527ddf1a66903194168784` |
| SP.DYN.LE00.IN | Life expectancy (H) | SP.DYN.LE00.IN.json | `0d50bbe4edf263fc2a7a62715ccdb9177ec0c2971a33a5a35f0bf31db5321583` |
| SP.DYN.IMRT.IN | Infant mortality (H) | SP.DYN.IMRT.IN.json | `4a2588b3c1e1dca0a825feb18d446ac38746dc58e32120a2b909380ea6a07af8` |
| SH.STA.STNT.ZS | Stunting (H) | SH.STA.STNT.ZS.json | `96294d3cddc0c92a518a33bb15f938db81a0b006f873a76882d469784d3d2b97` |
| NE.TRD.GNFS.ZS | Trade %GDP (κ) | NE.TRD.GNFS.ZS.json | `6fd3aa73cb4d55de6b716b12c29e358d8df267d319f92314b9ec6424b4c48a3e` |

## World Bank — Worldwide Governance Indicators (source 3)

| Code | Description | File | SHA-256 |
|---|---|---|---|
| GOV_WGI_CC.EST | Control of corruption (γ) | CC.EST.json | `6a81f83b882958a8e515ba8213ab2829965678b86f33c5e481382bf42d529d6f` |
| GOV_WGI_GE.EST | Govt effectiveness (γ alt) | GE.EST.json | `8825e9f11963ee4730e77961807b08f976f0842579f1ce40bd35f367d1dfa056` |

## Penn World Table

| Code | Description | File | SHA-256 |
|---|---|---|---|
| PWT 10.01 | labsh → ε primary proxy | pwt1001.xlsx (6 551 843 bytes) | `bf2b66c5fd8b465870eeab8bbfa3a57e73253a3236a933286259efbbb5fb67a2` |

## World Bank — debt subset (NB 13)

| Code | Description | File | SHA-256 |
|---|---|---|---|
| GC.DOD.TOTL.GD.ZS | Central govt debt, total (% of GDP) | GC.DOD.TOTL.GD.ZS.json | `6e66a75d0ca5b3c00338a563f9dc4e40159fe71deab88ac6ac99a2937d1bc9b6` |
| DT.DOD.DECT.GN.ZS | External debt stocks (% of GNI) | DT.DOD.DECT.GN.ZS.json | `8c8d5935218ae23249b8666495ab238b44f763d17b01912f1fb0807cb93d86cc` |
| DT.TDS.DECT.GN.ZS | Total debt service (% of GNI) | DT.TDS.DECT.GN.ZS.json | `4405c9b3dabf351cd057fd9f213015699c3f881d6fc192af6ed5fc5692f3020e` |
| GC.XPN.INTP.RV.ZS | Interest payments (% of revenue) | GC.XPN.INTP.RV.ZS.json | `f4038eb87711a79fadec92845f21851998b41b81b56beccdac574c72064079ff` |
| BN.CAB.XOKA.GD.ZS | Current account balance (% of GDP) | BN.CAB.XOKA.GD.ZS.json | `f325e9454f05d0d2c25ceeb7e1a177554db156d3475dad9f7fa9158ff1817f78` |
| FB.AST.NPER.ZS | Bank nonperforming loans (% of total) | FB.AST.NPER.ZS.json | `c473a8ced3c48b5097509e9b5285c7e457c42bb016ebf03b9933b732e433d63d` |
| FS.AST.PRVT.GD.ZS | Domestic credit to private sector (% of GDP) | FS.AST.PRVT.GD.ZS.json | `f78c25d533dc2c419dcebb5bb155bb1d5ab14d8dad2a940e9bfeafdc0da7ae76` |

## BIS

| Code | Description | File | SHA-256 |
|---|---|---|---|
| BIS_TOTCREDIT | BIS Total Credit Statistics | bis_totcredit.xlsx (1 691 336 bytes) | `3d7b72795c1136439c5f388f84a09d0ac564d3875a37f1a1591766424d87d087` |

## Appendix A.2 proxies (`scripts/run_A2_tech_evolution_gap.py`)

| Code | Description | File | SHA-256 |
|---|---|---|---|
| IP.PAT.RESD | Patent applications, residents (v_T proxy) | IP.PAT.RESD.json | `bd203b1e753b416c9be17800c06dbe795d4527e5684d63e51b07ce39247e1a94` |
| SE.SEC.ENRR | School enrolment, secondary (% gross; v_E proxy) | SE.SEC.ENRR.json | `35216132b729ba062d297551f5309e055d38aab06186635b98f231b3b6c4192c` |
| SP.POP.TOTL | Population, total (per-capita denominator) | SP.POP.TOTL.json | `aa5f4a0789420b544c1ee15251cc8b42a68ebaf66eb060fc13c46b738932a35f` |

## World Inequality Database

| Code | Description | File | SHA-256 |
|---|---|---|---|
| WID bulk | Full WID country-year-variable CSV bundle | wid_all_data.zip (853 923 419 bytes) | `9b00c7dad9fa41e64a7b77fc926e984aee18c0a9090e37b30dde4219ed603a01` |

## Quality of Government — Basic Time-Series (manual)

| Code | Description | File | SHA-256 |
|---|---|---|---|
| QoG Basic Jan-2024 | Quality of Government Basic Dataset | qog/qog_bas_ts.csv (19 371 193 bytes) | `e455eb5d23ea27c9fc6250c09ab9fc6782a910570854ccf1882ec5a62d1c8a6d` |

---

## Not hashed (volatile or parked)

- `data/tmp/markets/*.parquet` (43 files) — yfinance per-ticker daily close; refreshed on each `scripts/fetch_market_data.py` run.
- `data/tmp/gdelt/*.parquet` (5 files, incomplete) — GDELT timelinevolraw; rate-limited fetch.

## Regenerating

```bash
# from the repo root
(cd data/raw && find . -type f -not -path "*/.*" -exec sha256sum {} \;) | sort
```

A differing hash on a re-fetched file means the upstream dataset was
revised; record the change in `data/DATA_SOURCES.md` before
overwriting.
