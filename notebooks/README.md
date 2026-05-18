# `notebooks/`

Jupyter notebooks implementing the hierarchical-collapse model end-to-end:
data ingest → state panel construction → ODE calibration → hypothesis
tests → warning-signal composites. Notebook outputs are the inputs for
the follow-up analyses under `../scripts/` (Wave 1 through Wave 12).
14 active notebooks; full sweep ~2 min on warm cache.

> **Terminology note.** In this README "Phase 1/2/3" refers to the three
> notebook stages (model & calibration → warning signals → debt &
> markets). This is **not** the same as the "Wave 0/1/2/3/4/5b"
> nomenclature used in `hypothesis/v2/draft-sk.md`, which describes
> *collapse-case-set extensions* implemented as standalone scripts.

---

## 1. Setup

### Container

The project ships with a Jupyter pytorch image
(`quay.io/jupyter/pytorch-notebook:cuda12-python-3.11`). The compose file
bind-mounts the host repo into the container; all paths in this repo
resolve relatively, so the host and container locations can differ
without code changes.

```bash
docker compose up -d                              # start the stack
docker ps --format '{{.Names}}\t{{.Status}}'      # expect: jupyter  Up
```

JupyterLab is exposed at `http://localhost:8888` by default. For batch
execution see §3.

### Python dependencies

Base Jupyter pytorch image includes `pandas`, `numpy`, `scipy`,
`scikit-learn`, `matplotlib`, `pyarrow`. The following are additionally
required:

| Package | Used by |
|---|---|
| `pycountry` | `08_wid_A_refit.ipynb` (ISO3 ↔ WID code mapping) |
| `yfinance` | `15_market_indices_precollapse.ipynb` (currently parked) |
| `requests` | `15_market_indices_precollapse.ipynb` (GDELT API) |
| `openpyxl` | `02_construct_state.ipynb` (Penn World Table `.xlsx`) |

Install everything at once via the helper script:

```bash
# host
bash scripts/install_deps.sh

# container
docker exec -w <repo-path-in-container> jupyter bash scripts/install_deps.sh
```

The script reads `requirements.txt` at the repo root. Notebook 08 also
self-installs `pycountry` at runtime as a fallback.

### Data prerequisites

| Path | Source | Populated by |
|---|---|---|
| `data/raw/*.json` | WB Indicators API | NB 01 (auto) |
| `data/raw/pwt1001.xlsx` | Penn World Table 10.01 | manual download |
| `data/raw/wid_all_data.zip` | WID.world bulk export | manual download |
| `data/raw/qog/qog_bas_ts.csv` | Quality of Government (Jan 2024) | manual download |
| `data/raw/markets/*.parquet` *or* `data/tmp/markets/*.parquet` | yfinance | `scripts/fetch_market_data.py` |
| `data/raw/gdelt/*.parquet` *or* `data/tmp/gdelt/*.parquet` | GDELT 2.0 DOC API | `scripts/fetch_market_data.py` |
| `data/processed/state_panel.csv` | — | NB 02 |
| `data/processed/state_panel_wid.csv` | — | NB 08 |
| `data/processed/state_panel_debt.csv` | — | NB 14 |

See `data/README.md` for manual download instructions for PWT, WID, and
QoG (large files not redistributed in the repo).

---

## 2. Notebook catalog

All notebooks resolve project paths via `Path.cwd().parent` from
`notebooks/`, so they must be executed from this directory (this is the
default when launching from JupyterLab inside `notebooks/`, or via
`scripts/_run_all.sh` which `cd`s appropriately). NB 15 uses
`Path('..').resolve()` for the same effect.

### Phase 1 — Model construction and calibration

| Notebook | Purpose | Reads | Writes |
|---|---|---|---|
| `01_data_ingest.ipynb` | Pull 8 WB indicators (`SI.POV.GINI`, `GC.TAX.TOTL.GD.ZS`, `SP.DYN.LE00.IN`, `SP.DYN.IMRT.IN`, `SH.STA.STNT.ZS`, `NE.TRD.GNFS.ZS`, `CC.EST`, `GE.EST`) via `requests` to the WB Indicators API. Cached to JSON. **Requires internet.** | — | `data/raw/*.json` |
| `02_construct_state.ipynb` | Build the structural panel `(A, ε, H, κ, γ)` for 260 countries × 1960–2023. Conventions: `A = SI.POV.GINI / 100`; `ε = 1 − labsh` from PWT 10.01 with fallback to tax/GDP proxy; `H = mean(LE/85, 1 − IMR/100, 1 − stunt/100)` clipped to [0,1]; `κ = NE.TRD.GNFS.ZS / 200` clipped to [0,1]; `γ = 1 − (WGI_avg + 2.5)/5` averaged across `CC.EST` and `GE.EST`. | `data/raw/*.json`, `data/raw/pwt1001.xlsx` | `data/processed/state_panel.csv` (16 689 rows) |
| `03_model_simulation.ipynb` | Integrate the ODE system `(A, ε, H)` for representative regimes; render phase and regime plots. No statistical claims; pedagogical. | `data/processed/state_panel.csv` | `output/figures/03_phase.png`, `output/figures/03_regimes.png` |
| `04_calibration_country.ipynb` | **Deprecated.** Per-country calibration of `α, β, ρ, δ` — OOS R² < 0 across the board. Banner in NB references 04b. Retained for reproducibility of the negative result. | `data/processed/state_panel.csv` | `output/calibration_params.csv` |
| `04b_calibration_pooled.ipynb` | Pooled + partial-pooling calibration (single global parameter set with shrinkage). Supersedes 04. | `data/processed/state_panel.csv` | `output/calibration_compare.csv`, `output/calibration_shrunk.csv`, `output/figures/04b_pooled_fits.png` |
| `04c_A_equation_revision.ipynb` | **Intermediate (superseded by 04d).** A-equation functional-form sweep M0–M4 at annual resolution. Banner in NB references 04d for final fits and §08 for A-indicator change. | `data/processed/state_panel.csv` | `output/A_equation_compare.csv`, two PNG figures |
| `04d_A_equation_5yr.ipynb` | A-equation forms at 5-year resolution. **Final form fit.** Best model is M3 mean-reversion; with WID `top1/(top1+bot50)` it reaches OOS R² = +0.002 (formally identifiable, materially non-predictive). | `data/processed/state_panel.csv`, `data/processed/state_panel_wid.csv` | `output/A_equation_5yr_compare.csv`, two PNG figures |
| `05_hypothesis_tests.ipynb` | Hypotheses H1–H5 (dynamic ODE, threshold H, bifurcation, cross-sectional regression). Headline result: cross-sectional H5 partially supported with `κ` and `H` significant at `p ≤ 0.011` after Wave 2 V-Dem fill (n = 1 692). | `data/processed/state_panel.csv` | `output/figures/05_H2_rus.png`, `output/figures/05_H3.png`, `output/figures/05_H4.png` |
| `06_bifurcation.ipynb` | Numerical sweep of `κ` to find `κ_crit ≈ 0.4` and demonstrate two stable attractors below it (H4). | none from disk | `output/figures/06_attractor.png`, `output/figures/06_bifurcation.png` |
| `07_historical_collapses.ipynb` | Render USSR / RUS state-vector trajectory around 1991. Illustrative; no inference. | `data/processed/state_panel.csv` | `output/figures/07_ussr.png` |
| `08_wid_A_refit.ipynb` | Replace Gini-based `A` with WID `top1/(top1+bot50)` for 4× denser, 2× wider-distribution panel. Auto-installs `pycountry`; downloads ~hundreds of MB from WID. Refits the A equation; compares Gini vs WID identifiability. | `data/raw/wid_all_data.zip` | `data/processed/state_panel_wid.csv`, `output/A_gini_vs_wid_compare.csv`, `output/A_wid_equation_compare.csv`, two PNG figures |

### Phase 2 — Warning signals (structural panel only)

| Notebook | Purpose | Reads | Writes |
|---|---|---|---|
| `09_collapse_warning_signals.ipynb` | Build a per-`(case, year)` table of state values around 12 historical collapses (Arab Spring + post-Soviet + Middle East). Compute drive `D = ε(1−H) − κ(1−γ)`, `H_crit = ρ/(δ·ε)`, `H_margin`, and a `stress_flag` heuristic. This is the **input** for `scripts/run_augment_drive_vdem.py` (Wave 2). | `data/processed/state_panel.csv` | `output/collapse_warning_signals.csv`, two PNG figures |
| `10_warning_function_search.ipynb` | Rank scalar warning functions (single variable + simple combinations) by AUC + bootstrap CI. Establishes the ~0.75 single-channel ceiling. | `output/collapse_warning_signals.csv`, `data/processed/state_panel.csv` | `output/warning_signals_ranking.csv`, three PNG figures |
| `11_autocracy_control.ipynb` | Stricter control set: stable autocracies instead of stable democracies, to falsify the regime/income confound. Confirms that drive-D solo AUC = 0.96 vs OECD was an artefact; best remaining single channel ≈ 0.73. | `output/collapse_warning_signals.csv`, `data/processed/state_panel.csv` | `output/warning_signals_autocracy_ranking.csv`, `output/warning_signals_compare_controls.csv`, three PNG figures |
| `12_trajectory_warning.ipynb` | 5-year trajectory features (slopes, std over time). Single-notebook AUC ceiling ≈ 0.83; full ceiling (market + structural + debt + trajectory ≈ 0.97) emerges in NB 14 plus `scripts/run_full_composite_with_debt.py`. | `data/processed/state_panel.csv` | `output/level_vs_trajectory_compare.csv`, `output/trajectory_multivariate_coefs.csv`, `output/trajectory_warning_ranking.csv`, three PNG figures |

### Phase 3 — Debt and market layers

| Notebook | Purpose | Reads | Writes |
|---|---|---|---|
| `13_debt_ingest.ipynb` | Pull sovereign / external / private-credit indicators (`GC.DOD.TOTL`, `DT.DOD.DECT`, `DT.TDS.DECT.GN.ZS`, `FS.AST.PRVT.GD.ZS`, `BN.CAB.XOKA.GD.ZS`, etc.) from WB; BIS total credit `xlsx` if present. **Requires internet.** | — | `data/raw/*.json`, `data/raw/bis_totcredit.xlsx` |
| `14_trajectory_with_debt.ipynb` | Merge debt indicators into the trajectory panel and fit the LOCO-CV composite. Establishes the **n = 12 Wave-0 result AUC ≈ 0.90** and writes `state_panel_debt.csv`, the canonical input for all subsequent script-based analyses. | `data/processed/state_panel.csv`, debt JSONs | `data/processed/state_panel_debt.csv`, `output/debt_composite_coefs.csv`, `output/debt_trajectory_ranking.csv`, two PNG figures |
| `15_market_indices_precollapse.ipynb` | Equity / FX / commodity / VIX features around collapses; GDELT protest themes. **Currently parked** — requires live yfinance + GDELT (host IP repeatedly throttled by GDELT's 1 req / 5 s rate limit). Cached parquets moved from `data/raw/{markets,gdelt}/` to `data/tmp/{markets,gdelt}/`. Commented out in `_run_all.sh`. Reactivation steps: see `data/README.md`. | `data/raw/markets/*.parquet`, GDELT API | `output/market_composite_loco_summary.csv`, `output/market_composite_loco_predictions.csv`, `output/market_plus_protest_features.csv`, `output/market_signal_ci.csv`, two PNG figures |

---

## 3. Running

### Interactive

```bash
docker compose up -d
# then open http://localhost:8888 in a browser
```

Run notebooks in numeric order — every notebook beyond 01 depends on
artefacts produced by earlier ones. NB 02 is the critical bottleneck;
without `state_panel.csv` nothing downstream works.

### Batch (full pipeline)

```bash
# from the repo root
bash scripts/_run_all.sh &
tail -f run.log
```

`_run_all.sh` invokes `jupyter nbconvert --to notebook --execute --inplace`
sequentially for NB 01–14 (NB 15 commented out). Per-cell timeout
1500 s, per-notebook 1800 s. Auto-uses `.venv/bin/jupyter` if present.
**Runtime ~2 min on warm cache.** As of 2026-05-18: **14/14 notebooks
return rc = 0** (last verified end-to-end). Together with
`_run_all_scripts.sh` the full pipeline is ~7 min and produces 78 CSVs
+ 28 PNGs, 0 stale artefacts.

### Selective re-run

```bash
# from the repo root
jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=1500 \
    notebooks/09_collapse_warning_signals.ipynb
```

---

## 4. Implementation conventions

### Path resolution

All notebooks except 15: `BASE = Path.cwd().parent`, then
`PROC = BASE / 'data' / 'processed'`, `OUT = BASE / 'output'`,
`FIG = BASE / 'output' / 'figures'`. Hence notebooks must be opened from
`notebooks/`, not from the repo root — JupyterLab does this
automatically when you double-click the file. `_run_all.sh` `cd`s to
the project root and passes notebook paths explicitly.

NB 15 uses `ROOT = Path('..').resolve()` for the same effect.

### Variable conventions (NB 02 → all downstream)

- `A` ∈ [0, 1] = `SI.POV.GINI / 100` (or `top1/(top1+bot50)` from WID in NB 08+)
- `eps` ∈ [0, 1] = `1 − labsh` from PWT, fallback tax-share
- `H` ∈ [0, 1] = mean of three normalised health components
- `kappa` ∈ [0, 1] = `trade%GDP / 200`, clipped
- `gamma` ∈ [0, 1] = `1 − (WGI_estimate + 2.5)/5`, lower WGI → higher γ

### Drive formula

NB 09 and all downstream:

```
drive = eps * (1 - H) - kappa * (1 - gamma)
```

Scripts in `scripts/` that post-1996-extend γ via V-Dem use
`gamma_filled` and `drive_filled = eps*(1−H) − kappa*(1−gamma_filled)`.
The structural panel `state_panel_debt.csv` is the canonical handover
artefact; V-Dem extension lives in the scripts, not in any notebook.

### LOCO-CV (NB 14 + scripts)

Identical protocol notebook → scripts: hold out each positive case;
5-fold split the negatives; train-fold median imputation;
`LogisticRegression(C=1, class_weight='balanced')`; `StandardScaler`;
AUC + 2000-resample bootstrap CI + 2000-permutation `p`.

---

## 5. Known issues and limitations

- **NB 04** deprecated (per-country fits don't converge); banner in the
  first markdown cell points to 04b.
- **NB 04c** intermediate; final fits live in 04d, A indicator is
  replaced in 08.
- **NB 15** parked (see Phase 3 table). Active fork lives in
  `scripts/run_protest_standalone.py` + `scripts/fetch_market_data.py`.
- **Header bug fixed in NB 15**: `# Notebook 12 — Market` corrected to
  `# Notebook 15` (per 2026-05-17 changelog).
- **Slope features** (NB 12, NB 14, and several scripts) compute time
  as `y.index.values - min` rather than `year.values - min`. This is
  numerically equivalent only because the structural panel is a
  contiguous yearly grid per `iso3`; if rows were ever dropped or
  re-indexed pre-slope, units would silently become per-row. Documented
  rather than fixed because the structural panel is never modified
  post-construction.
- **WB API throttling.** NB 01 and 13 occasionally rate-limit on bulk
  downloads. Re-run will skip cached files; partial failures don't
  corrupt the cache.

---

## 6. Pointers

- Follow-up analyses (Wave 1–5b case-set extensions, contagion,
  network DiD): `scripts/README.md`.
- Theoretical framing: `paper.pdf` (Sestak 2026, ED inequality, <https://arxiv.org/abs/2605.12037>),
  `hypothesis/v2/draft-sk.md` (current empirical synthesis),
  `hypothesis/v2/popis.md` (lay-language companion).
- Data provenance and manual-download instructions: `data/README.md`,
  `data/DATA_SOURCES.md`, `data/MANIFEST.md`.
- Changelog: `hypothesis/v1/changelog.md`.
