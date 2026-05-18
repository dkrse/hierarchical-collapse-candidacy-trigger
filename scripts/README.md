# `scripts/`

Standalone Python runners and shell helpers — equivalents of selected
notebooks plus follow-up analyses (Wave 1 through Wave 12) that can be
executed outside JupyterLab (CI, cron, batch reruns, follow-up
experiments). 25 active `run_*.py` scripts; full sweep takes ~4 min
on a warm cache (wave5b dominates at ~2 min).

All `run_*.py` files resolve the project root relatively
(`ROOT = Path(__file__).resolve().parent.parent`), so they can be invoked
from any working directory as long as the script file stays inside
`scripts/`. Outputs land in `output/` and `output/figures/` under the
repo root.

---

## 1. Setup

### Container

The project ships with a Jupyter pytorch image (`quay.io/jupyter/pytorch-notebook:cuda12-python-3.11`).
The repo is bind-mounted into the container; paths in this repo resolve
relatively, so the host and container locations can differ.

Start the stack (host):

```bash
docker compose up -d
```

Confirm the container is healthy:

```bash
docker ps --format '{{.Names}}\t{{.Status}}'      # expect: jupyter   Up
```

### Python dependencies

Required packages (all are in the base Jupyter pytorch image except where
noted):

| Package | Used by |
|---|---|
| `pandas`, `numpy`, `scipy` | every script |
| `scikit-learn` | LOCO models, NN matching, scalers |
| `matplotlib` | `run_pre_warning_trajectory.py` (figures) |
| `pyarrow` | reading cached parquet market data |
| `yfinance` | `fetch_market_data.py` only (needs internet) |
| `requests` | `run_protest_standalone.py`, `fetch_market_data.py` (GDELT/Yahoo) |
| `pycountry` | notebook 08 (not scripts) — kept here for completeness |

Install everything at once via the helper script (uses `requirements.txt`
at the repo root):

```bash
# host
bash scripts/install_deps.sh

# container
docker exec -w <repo-path-in-container> jupyter bash scripts/install_deps.sh
```

`fetch_market_data.py` auto-installs `yfinance`, `pyarrow`, `requests`
on first run if absent; the other runners assume the env is ready.

### Data prerequisites

Scripts expect the following directories populated (created by notebooks
01–14):

```
data/raw/                       # raw WB JSON, WID zip, PWT xlsx, QoG CSV
data/raw/markets/               # cached yfinance parquet files (or)
data/tmp/markets/               # parked location after 2026-05-17
data/raw/qog/qog_bas_ts.csv     # Quality of Government Basic dataset (19 MB)
data/processed/state_panel.csv  # base 5-tuple panel (16 689 rows)
data/processed/state_panel_debt.csv  # base + debt indicators
output/collapse_warning_signals.csv  # produced by notebook 09
```

If any of these is missing, run the upstream notebook first
(see `notebooks/README.md`) or invoke the corresponding generator.

---

## 2. Running

### Single script

From the repo root:

```bash
python3 scripts/run_wave3_historical_cases.py
```

Or from anywhere (paths are resolved relative to the script file):

```bash
python3 /path/to/repo/scripts/run_wave3_historical_cases.py
```

Inside the container (substitute the actual container mount path):

```bash
docker exec -w <repo-path-in-container> jupyter \
    python3 scripts/run_wave3_historical_cases.py
```

All scripts log progress to stdout with `flush=True`; redirect for
long-running jobs.

### Full notebook pipeline (`_run_all.sh`)

```bash
bash scripts/_run_all.sh            # from repo root, or
bash /path/to/repo/scripts/_run_all.sh
tail -f run.log                     # log lives next to the repo root
```

`_run_all.sh` derives the repo root from its own location
(`$(dirname "${BASH_SOURCE[0]}")/..`), so it works from any cwd.

Runs notebooks 01–14 sequentially via `nbconvert`, per-cell timeout
1500 s, per-notebook 1800 s. Notebook 15 is currently parked (commented
out) — it requires live GDELT/Yahoo and was excluded after the 2026-05-17
parking decision.

### Reproducing the v2 follow-up chain

From the repo root:

```bash
# Wave 2 — V-Dem corruption fill (gamma_filled coverage 70 → 128 collapse rows)
python3 scripts/run_augment_drive_vdem.py

# Wave 3 — extend collapse case set 17 → 29 with new collapse types
python3 scripts/run_wave3_historical_cases.py

# Wave 3b — regional contagion event study (naive null distribution)
python3 scripts/run_contagion_event_study.py

# Wave 4 — network DiD with matched non-regional controls
python3 scripts/run_wave4_network_did.py

# Wave 5b — global contagion with robust z-scores (median + MAD)
python3 scripts/run_wave5b_global_contagion_robust.py
```

Each script writes its own CSV outputs under `output/`; none of these
modify the structural panel files.

---

## 3. Script catalog

Grouped by analytical phase. Inputs are read from the project root;
outputs are written to `output/` unless noted.

### 3.1 Data ingestion and panel augmentation

| Script | Purpose | Key inputs | Key outputs |
|---|---|---|---|
| `fetch_market_data.py` | Pre-populate `data/raw/markets/` (yfinance) and `data/raw/gdelt/` for notebook 15. Idempotent and cache-aware. **Requires internet.** | none | `data/raw/markets/*.parquet`, `data/raw/gdelt/*.parquet` |
| `run_augment_drive_vdem.py` | Wave 2 V-Dem augmentation: merge QoG V-Dem corruption (`vdem_corr`) into `collapse_warning_signals.csv`, recompute `drive_filled = ε(1−H) − κ(1−γ_filled)`, re-run combined LOCO ablation with extended structural features. | `output/collapse_warning_signals.csv`, `data/raw/qog/qog_bas_ts.csv`, market parquets | `output/collapse_warning_signals_extended.csv`, `output/market_struct_extended_*.csv` |

### 3.2 Appendix A — falsifiability tests for the drift-through-threshold hypothesis

| Script | Hypothesis tested | Verdict |
|---|---|---|
| `run_A1_cumulative_drive.py` | Pre-collapse cohort has higher cumulative drive `∫ D dt` over a 10-year window than stable controls. OLS `ΔA ~ mean_D + A_start + is_collapse`, cluster-robust SE. | **Partially falsified** — `is_collapse = −0.065, p=0.021` after partialling out `mean_D` and `A_start`. |
| `run_A1v2_critical_slowing_down.py` | Pre-collapse cohort shows rising `std(A)`, `AR1(A)`, `skew(A)` (Scheffer 2009 CSD signature). | **Inverse** — collapse cohort has *lower* AR1(A) (p=0.014); inconsistent with Scheffer prediction at annual cadence. |
| `run_A2_tech_evolution_gap.py` | `ΔA(5y, 10y) ~ z(Δlog patents/cap) − z(Δsecondary enrolment) + A_start`. **Auto-downloads** `IP.PAT.RESD`, `SE.SEC.ENRR`, `SP.POP.TOTL` from WB API (~60 s, cached as JSON). | **Falsified** in this operationalisation — `β_gap` insignificant at both horizons (p=0.59 and 0.90). |

Outputs: `output/A1_*.csv`, `output/A1v2_*.csv`, `output/A2_*.csv`.

### 3.3 Discrimination composite and trajectory analysis

| Script | Purpose | Output |
|---|---|---|
| `run_drive_correlation.py` | Pearson + Spearman of 30 market signals vs 7 structural signals across all collapse + control windows; LOCO ablation `market-only / market+structural / market+structural+debt`. Builds the orthogonality argument in §11.2 of `zistenia-sk-01.md`. | `output/market_vs_drive_correlation.csv`, `output/market_struct_combined_*.csv` |
| `run_full_composite_with_debt.py` | 4-way LOCO ablation `market / +structural / +debt / +trajectory` on the merged debt panel (`state_panel_debt.csv`). Establishes the headline AUC 0.903 (Wave 0) and shows the trajectory layer's contribution. | `output/market_struct_debt_features.csv`, `output/full_composite_loco_*.csv` |
| `run_pre_warning_trajectory.py` | Compute year-by-year `[ref-10, ref-1]` z-separation of structural and debt indicators between collapse and control cohorts. Produces the §14 two-stage table (chronic profile + acute inflection). Saves PNG figures. | `output/pre_warning_trajectory.csv`, `output/figures/pre_warning_trajectory.png` |
| `run_protest_standalone.py` | Adds GDELT protest theme counts as a market-side feature; runs LOCO with the extra layer. **Requires internet** for GDELT; will hit rate-limit (1 req / 5 s) and may cool down the host IP. Currently parked alongside notebook 15. | `output/protest_*.csv` |

### 3.4 Sample-extension and case set evolution

| Script | What it extends | New cases / coverage |
|---|---|---|
| `run_wave1_historical_cases.py` | Adds 5 historical EM financial crises to the case set. Downloads missing tickers (`^MERV`, `ARSUSD=X`, `^KS11`, `KRWUSD=X`) with 45-s timeout. | n_pos: 12 → 17. AUC: 0.903 → 0.967, CI [0.91, 1.00]. |
| `run_wave3_historical_cases.py` | Adds **10 new cases** spanning 6 new collapse types: separation (Yugoslavia, Czechoslovakia), regime_failure (USSR), hyperinflation (Zimbabwe), foreign_intervention (Afghanistan), revolution (Iran, Sudan 2019), additional coups (Egypt 2013 Sisi, Myanmar 2021, Sudan 1989). Tier A uses full feature set; Tier B (pre-1995) is structural-only. Reports **per-collapse-type AUC**. | n_pos: 17 → 29. Best model: market+structural AUC = 0.982; full 49-feature AUC = 0.876 (drops due to partial coverage). |

### 3.5 Contagion / spillover analyses (Wave 3b–5b)

| Script | Design | What it adds |
|---|---|---|
| `run_contagion_event_study.py` | **Regional, after-only event study.** For each collapse `(c, t_c)`, regional peers from the same HT-region (`ht_region` 1–10) are compared between `[t_c-3, t_c-1]` and `[t_c, t_c+2]`, vs the same peer's behaviour around 5 random stable years. Paired t-test per indicator, per case, per collapse type. | Per-type contagion direction: positive for separation/coup/civil_war, negative for revolution/currency_crisis; null for arab_spring (chain events filtered out). |
| `run_wave4_network_did.py` | **Network DiD with matched controls.** For every regional peer, find the 1-nearest-neighbour from outside its region matched on pre-event `(A, ε, H, κ, γ_filled)` at `t_c - 2`. DiD estimator `(Δpeer post-pre) − (Δmatch post-pre)`; cluster-robust SE on peer iso3. | Sharper inferential numbers; reveals **EGY 2013 (Sisi)** DiD drive +0.035 (p=0.013) — overturns the naive "isolated coup" interpretation. |
| `run_wave5_global_contagion.py` | **Global event study, mean+std null (deprecated).** Same window logic as Wave 3b but expanded to *all* countries in the panel, not just regional peers. Numerically unstable: division by near-zero null std produces |z|>50 outliers in small-panel countries. Kept for reproducibility; **prefer `5b`.** | — |
| `run_wave5b_global_contagion_robust.py` | **Robustified global event study.** Replaces mean+std null with `median + 1.4826·MAD`, floors the scale at 0.005, clips `|z| ≤ 5`, requires `n_null ≥ 4`. Reports Mann–Whitney U (same-region vs non-region) and Wilcoxon signed-rank (each group vs 0). | Stable z-distribution (median 0.08, std 1.92, q05–q95 = [−3.2, +3.6], 4.6 % saturated at clip). Same-region drive > non-region: **p = 0.006**; A: **p < 0.0001**. New finding: regional peers' H drops by **−0.46 σ**, p < 0.0001 (spillover into bottom-of-distribution health). |

### 3.6 Wave 6–12 follow-up scripts

`run_wave6_robustness.py`, `run_wave7_global_trend.py`,
`run_wave7b_fertility_trend.py`, `run_wave7c_demographic_drive.py`,
`run_wave7d_granger.py`, `run_wave8_per_country_granger.py`,
`run_wave8b_h5_hdemo.py`, `run_wave8c_nested_cv.py`,
`run_wave9_stratified_granger.py`, `run_wave10_panel_fe.py`,
`run_wave11_migration_interaction.py`, `run_wave12_forward_look.py`,
`run_wave12b_market_overlay.py`. All ~1–4 s each. wave7c was restored
2026-05-18; it derives `H_demo = clip(TFR/6, 0, 1)` and `D_demo` from
`wave7b_fertility_global.csv` and feeds `run_wave7d_granger.py`.

### 3.7 Batch helpers

| File | Purpose |
|---|---|
| `install_deps.sh` | Install all Python deps from `requirements.txt`. Auto-falls-back to a local `.venv/` on PEP 668 hosts (Debian/Ubuntu). `PY=`, `VENV=`, extra pip args all honoured. |
| `_run_all.sh` | Execute notebooks 01–14 sequentially via `jupyter nbconvert --to notebook --execute --inplace`. Per-cell timeout 1500 s, per-notebook 1800 s. Writes a structured log to `run.log`. Auto-uses `.venv/bin/jupyter` if present. **Runtime ~2 min warm.** NB 15 commented out — uncomment in the `NBS` array to re-enable. |
| `_run_all_scripts.sh` | Run all 25 `run_*.py` in dependency order; continues on per-script failure; logs to `scripts.log` with per-script rc and elapsed. Skips `fetch_market_data.py`, `run_protest_standalone.py`, and deprecated `run_wave5_global_contagion.py` by default (set `INCLUDE_PARKED=1` to include them). Auto-uses `.venv/bin/python` if present (`PY=` overrides). **Runtime ~4 min warm.** |

---

## 4. Implementation conventions

These are stable across all `run_*.py` files; useful to know when
extending or debugging.

### Reference-year window convention

All Wave 3+ scripts use `int(pd.Timestamp(ref_date).year)` for the
reference year. Event-study windows are inclusive year ranges:
`[ref_year + PRE_WIN[0], ref_year + PRE_WIN[1]]` for the pre-window,
typically `(-3, -1)`; post-window typically `(0, +2)`.

### Drive convention

`drive_filled = ε·(1−H) − κ·(1−γ_filled)`, where `γ_filled` is the
WGI-based `gamma` extended with V-Dem `vdem_corr` for pre-1996
country-years. Older scripts (`run_wave1_historical_cases.py`,
`run_full_composite_with_debt.py`) use the raw `gamma` field directly;
this matches the v1-era numbers reported in the draft.

### Buffer rule

Peer selection (contagion, DiD, global contagion) excludes any iso3
that has its own collapse within `± 5 years` of the event under
analysis. The same buffer is applied to the null-reference year
sampling. This prevents bilateral leakage between cases.

### LOCO-CV protocol

`run_loco(df, feature_cols, miss_threshold=0.70)`:

1. Drop features with > 70 % NaN on the positive class.
2. Hold out each collapse row individually; train on the other 16
   (or 28) positives + all 60 negatives.
3. Split the negatives into 5 folds (`KFold(random_state=42)`) and
   produce out-of-fold predictions for them.
4. Train-fold median imputation; `StandardScaler`; `LogisticRegression`
   `C=1, max_iter=2000, class_weight='balanced'`.
5. AUC + 95 % bootstrap CI (2000 resamples, `np.random.default_rng(7)`).
6. Permutation `p` from 2000 label shuffles.

### Known fragile assumption (not a bug)

Slope computations use the DataFrame row index as the time axis:
`t = (y.index.values - y.index.values.min())`. This is equivalent to
year-difference only because the structural panel is built on a
contiguous yearly grid per `iso3`; if rows were ever dropped or
re-indexed before reaching `window_stats`, slope units would silently
become per-row. The current pipeline never does this, but anyone
extending the panel construction should be aware.

### Random seeds

Bootstrap: `rng = np.random.default_rng(7)`. Permutation: same.
LOCO control fold split: `KFold(random_state=42)`. Wave 5 / 5b
peer-null sampling: `rng = np.random.default_rng(42)` / `7`.
Re-runs are deterministic.

---

## 5. Output catalog

Selected non-figure outputs, ordered roughly by phase. All under
`output/`. Refer to individual scripts for the full feature
dictionary in each CSV.

| File | Producer | Content |
|---|---|---|
| `collapse_warning_signals.csv` | notebook 09 | Drive `D` and component stats per `(case, year)` |
| `collapse_warning_signals_extended.csv` | `run_augment_drive_vdem.py` | + V-Dem `vdem_corr`, `gamma_filled`, `drive_filled` |
| `market_vs_drive_correlation.csv` | `run_drive_correlation.py` | 30 market × 7 structural Pearson/Spearman |
| `full_composite_loco_summary.csv` | `run_full_composite_with_debt.py` | 4-way ablation Wave 0 |
| `wave1_loco_summary.csv` | `run_wave1_historical_cases.py` | 4-way ablation n_pos=17 |
| `pre_warning_trajectory.csv` | `run_pre_warning_trajectory.py` | z-separation per signal × lag |
| `A1_cumulative_drive_*.csv` | `run_A1_cumulative_drive.py` | A.1 window stats + OLS |
| `A1v2_csd_*.csv` | `run_A1v2_critical_slowing_down.py` | CSD test outputs |
| `A2_tech_evol_*.csv` | `run_A2_tech_evolution_gap.py` | Patents/edu gap regression |
| `wave3_features.csv` | `run_wave3_historical_cases.py` | n=89 cases × 37 features |
| `wave3_coverage.csv` | `run_wave3_historical_cases.py` | Per-case feature-layer availability |
| `wave3_loco_summary.csv` | `run_wave3_historical_cases.py` | 5-model ablation incl. struct-only |
| `wave3_per_type_auc.csv` | `run_wave3_historical_cases.py` | AUC by `collapse_type` |
| `contagion_peer_response.csv` | `run_contagion_event_study.py` | 570 peer-event rows |
| `contagion_per_type.csv` | `run_contagion_event_study.py` | Per-type contagion direction |
| `wave4_did_peer_match.csv` | `run_wave4_network_did.py` | 363 peer-match DiD rows |
| `wave4_did_per_type.csv` | `run_wave4_network_did.py` | Cluster-robust DiD by type |
| `wave5b_all_responses.csv` | `run_wave5b_global_contagion_robust.py` | 7316 global peer responses |
| `wave5b_region_test.csv` | `run_wave5b_global_contagion_robust.py` | Same vs non-region Wilcoxon |
| `wave5b_country_rezonance.csv` | `run_wave5b_global_contagion_robust.py` | Per-peer median `|z|` |
| `wave5b_top_responders.csv` | `run_wave5b_global_contagion_robust.py` | Top ±5 responders per case |

---

## 6. Troubleshooting

**No cached market parquets.** Check both `data/raw/markets/` and
`data/tmp/markets/` — after the 2026-05-17 parking decision the cache
was moved to `tmp/`. Wave 3 onwards auto-discovers both locations;
`run_full_composite_with_debt.py` and `run_wave1_historical_cases.py`
still expect `raw/markets/` only (move or symlink as needed).

**`ModuleNotFoundError: pandas` from the host shell.** The scripts
target the container's Python environment. Either install the deps on
the host (see §1) or invoke through `docker exec` with the container's
mount path as the working dir. The scripts themselves no longer
hard-code a container path, so any working directory is fine.

**GDELT rate-limit / IP cool-down.** `run_protest_standalone.py` and
notebook 15 hit GDELT directly with a 5-s sleep between requests; an
IP that has been cooled-down can stay locked for hours. Use a different
egress (host network, VPN) or migrate to ACLED. See `data/README.md`
for the parked GDELT cache.

**Tier B cases get NaN market features in Wave 3.** Expected — pre-yfinance
cases (USSR 1991, Yugoslavia, Czechoslovakia, Iran 1979, Sudan 1989) have
no market data. The Wave 3 script reports a `structural+debt+trajectory
(no mkt)` model row for fair comparison on these cases.

**Wave 5 produces extreme |z| values.** Use `run_wave5b_*` instead.
Wave 5 is kept only for diff-against-baseline reproducibility.

---

## 7. Pointers

- Notebooks: `notebooks/README.md` (pipeline overview, manual steps).
- Data provenance: `data/README.md`, `data/DATA_SOURCES.md`,
  `data/MANIFEST.md`.
- Theoretical framing: `paper.pdf` (Sestak 2026, ED inequality, <https://arxiv.org/abs/2605.12037>) plus
  `hypothesis/v2/draft-sk.md` (current empirical synthesis) and
  `hypothesis/v2/popis.md` (lay summary).
- Changelog: `hypothesis/v1/changelog.md`.
