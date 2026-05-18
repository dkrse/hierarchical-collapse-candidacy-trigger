#!/bin/bash
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
# Prefer local venv if present
if [ -x "$ROOT/.venv/bin/jupyter" ]; then
  export PATH="$ROOT/.venv/bin:$PATH"
fi
LOG="$ROOT/run.log"
: > "$LOG"
NBS=(
  notebooks/01_data_ingest.ipynb
  notebooks/02_construct_state.ipynb
  notebooks/03_model_simulation.ipynb
  notebooks/04_calibration_country.ipynb
  notebooks/04b_calibration_pooled.ipynb
  notebooks/04c_A_equation_revision.ipynb
  notebooks/04d_A_equation_5yr.ipynb
  notebooks/05_hypothesis_tests.ipynb
  notebooks/06_bifurcation.ipynb
  notebooks/07_historical_collapses.ipynb
  notebooks/08_wid_A_refit.ipynb
  notebooks/09_collapse_warning_signals.ipynb
  notebooks/10_warning_function_search.ipynb
  notebooks/11_autocracy_control.ipynb
  notebooks/12_trajectory_warning.ipynb
  notebooks/13_debt_ingest.ipynb
  notebooks/14_trajectory_with_debt.ipynb
  # 15_market_indices_precollapse.ipynb skipped: needs internet (Yahoo+GDELT) — run manually after local data fetch
)
mkdir -p /tmp/exec_nb
for nb in "${NBS[@]}"; do
  echo "=== START $nb $(date +%T) ===" >> "$LOG"
  timeout 1800 jupyter nbconvert --to notebook --execute "$nb" \
    --output-dir /tmp/exec_nb \
    --ExecutePreprocessor.timeout=1500 >> "$LOG" 2>&1
  echo "=== END $nb rc=$? $(date +%T) ===" >> "$LOG"
done
echo "ALL DONE $(date +%T)" >> "$LOG"
