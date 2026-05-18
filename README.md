# hierarchy-dynamics

**Author:** krse (Kristian Sestak, <kristian.sestak@gmail.com>,
ORCID [0009-0002-1455-5915](https://orcid.org/0009-0002-1455-5915))
**License:** MIT (see [`LICENSE`](LICENSE))
**Repo:** <https://github.com/dkrse/hierarchical-collapse-candidacy-trigger>

Empirical test of a hierarchical-collapse dynamical model.

State vector: `s(t) = (A, ε, H, κ, γ)` on a panel of 260 countries
× 1960–2023 (16,689 country-years), with drive
`D = ε(1−H) − κ(1−γ)`. Two distinct claims tested separately:
the generative ODE (falsified at the country-year level) and the
discriminative composite (nested-CV AUC 0.91, peak post-selection
0.98 on 29 historical collapses).

## Layout

```
notebooks/        01–15 .ipynb (canonical pipeline)
scripts/          run_*.py follow-ups + batch runners
                  + install_deps.sh + _run_all.sh + _run_all_scripts.sh
data/raw/         WB / WID / debt / market caches
data/processed/   state_panel.csv (+ A_wid, debt, market panels)
data/MANIFEST.md  SHA-256 of raw inputs
output/           *.csv result tables
output/figures/   PNGs
hypothesis/v3/    current paper draft (paper.tex, paper.pdf)

INSTALL.md        full reproducibility / one-liner pipeline
```

## Quick start

```bash
bash scripts/install_deps.sh && \
    bash scripts/_run_all.sh && \
    bash scripts/_run_all_scripts.sh
```

End-to-end runtime on a warm cache is ~7 min (notebooks ~2 min,
scripts ~4 min, with `run_wave5b` dominating the scripts stage).
See `INSTALL.md` for cold-cache caveats (WID download for NB 08),
PEP-668 virtualenv handling and troubleshooting.

The paper itself lives in `hypothesis/v3/paper.tex`. To rebuild
the PDF after a re-run:

```bash
cd hypothesis/v3 && latexmk -pdf paper.tex
```

## Notebook pipeline (NB 01–15)

### Phase 1, model and calibration

1. `01_data_ingest` — pulls 8 WB indicators (cached; safe to re-run).
2. `02_construct_state` — builds normalised (A, ε, H, κ, γ) panel.
3. `03_model_simulation` — ODE integrator + regime plots.
4. `04_calibration_country` — deprecated per-country fit (OOS R² < 0).
5. `04b_calibration_pooled` — pooled + partial-pooling calibration.
6. `04c_A_equation_revision` — A-equation functional forms M0–M4, annual.
7. `04d_A_equation_5yr` — same M0–M4 refit at 5-year resolution (final form).
8. `05_hypothesis_tests` — H1 to H5.
9. `06_bifurcation` — κ sweep, κ_crit.
10. `07_historical_collapses` — RUS / USSR.
11. `08_wid_A_refit` — replace Gini-based A with WID `s_top1 / (s_top1 + s_bot50)`, refit M0–M4.

### Phase 2, warning signals

12. `09_collapse_warning_signals` — were state-vector values in warning zone before historical collapses?
13. `10_warning_function_search` — rank scalar functions of state.
14. `11_autocracy_control` — stricter control (stable autocracies).
15. `12_trajectory_warning` — 5-yr trajectory features.

### Phase 3, debt and market signals

16. `13_debt_ingest` — sovereign / external / private debt indicators.
17. `14_trajectory_with_debt` — augment trajectory composite with debt features. Produces `state_panel_debt.csv` (canonical input for scripts).
18. `15_market_indices_precollapse` — equity / FX / spread / commodity signals 1–2 yr pre-collapse. Requires internet (Yahoo Finance + GDELT); parked.

## Helper scripts (`scripts/run_*.py`)

26 standalone follow-up scripts, split into two tiers.

**Wave pipeline (a):** `run_wave1_*` through `run_wave12b_*` (Wave 7c
is re-derived from `wave7b_fertility_global.csv` by
`run_wave7c_demographic_drive.py`).

**Ad-hoc analyses (b):** `run_A1_cumulative_drive`,
`run_A1v2_critical_slowing_down`, `run_A2_tech_evolution_gap`,
`run_pre_warning_trajectory`, `run_full_composite_with_debt`,
`run_contagion_event_study`, `run_drive_correlation`,
`run_augment_drive_vdem`, `fetch_market_data`,
`run_paper_figures` (regenerates the five PNGs included in the paper
from the latest CSVs).

`run_wave5_global_contagion.py` is retained for audit but deprecated
in favour of `run_wave5b_global_contagion_robust.py` (numerical-noise
issues with the non-robust scale); `run_protest_standalone.py` is
parked since the GDELT ingest was abandoned.

Run everything via `bash scripts/_run_all_scripts.sh` (auto-uses
`.venv/bin/python` if present; skips parked + deprecated by default).

## Data caveats

- **ε proxy:** PWT `labsh` has no stable REST API; we use
  `GC.TAX.TOTL.GD.ZS` (tax/GDP) scaled to [0, 1] as a proxy.
  Replace with PWT download once available.
- **A indicator:** initially WB Gini; replaced by WID
  `s_top1 / (s_top1 + s_bot50)` in `08_wid_A_refit.ipynb`.
- **KOF Globalisation Index:** requires registration; we substitute
  trade %GDP `NE.TRD.GNFS.ZS / 200` for κ.
- **USSR pre-1991:** absent from WB; H2 / notebook 07 fall back to
  RUS post-1991 with an explicit gap note.
- **Stunting (`SH.STA.STNT.ZS`):** sparse pre-1990; H falls back to
  LE + IMR mean.

## Cross-references (read-only)

- `../analysis/output/timeseries_piketty.csv` (sibling project) —
  consumed by notebook 05 (H3) if present. Do not modify.

## Pointers

- **Full reproducibility:** `INSTALL.md`
- **Per-notebook catalogue:** `notebooks/README.md`
- **Per-script catalogue:** `scripts/README.md`
- **Data provenance:** `data/README.md`, `data/DATA_SOURCES.md`, `data/MANIFEST.md`
- **Current paper draft:** `hypothesis/v3/paper.tex` / `paper.pdf`

## License

The code and accompanying analysis materials in this repository are
released under the **MIT License**; see [`LICENSE`](LICENSE) for the
full text. The upstream datasets retain their own licenses:

- World Bank Open Data — CC BY 4.0
- Penn World Table 10.01 — CC BY 4.0
- WID.world — CC BY 4.0
- BIS Total Credit Statistics — BIS terms (research / non-commercial)
- Quality of Government Basic Dataset — redistribution with
  attribution; underlying indicators (V-Dem, Polity, etc.) retain
  their respective licenses

See `data/DATA_SOURCES.md` for full provenance and license details.
