#!/bin/bash
# Run every standalone Wave 1-12 + Appendix script sequentially.
# Continues on failure; per-script exit code recorded in scripts.log.
#
# Skipped by default:
#   - fetch_market_data.py        (needs internet; populates caches)
#   - run_protest_standalone.py   (parked; GDELT rate-limited)
#   - run_wave5_global_contagion.py (deprecated; prefer 5b)
# Override with INCLUDE_PARKED=1 to run them anyway.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
LOG="$ROOT/scripts.log"
: > "$LOG"

# Pick Python: prefer activated venv, then $PY, then python3.
if [ -x "$ROOT/.venv/bin/python" ] && [ -z "${PY:-}" ]; then
  PY="$ROOT/.venv/bin/python"
fi
PY="${PY:-python3}"
echo "Using interpreter: $PY" | tee -a "$LOG"

# Ordered list (matches scripts/README.md catalogue: data aug → composites
# → appendix A → waves 1, 3, 3b, 4, 5b, 6-12).
SCRIPTS=(
  run_augment_drive_vdem.py
  run_drive_correlation.py
  run_full_composite_with_debt.py
  run_pre_warning_trajectory.py
  run_A1_cumulative_drive.py
  run_A1v2_critical_slowing_down.py
  run_A2_tech_evolution_gap.py
  run_wave1_historical_cases.py
  run_wave3_historical_cases.py
  run_contagion_event_study.py
  run_wave4_network_did.py
  run_wave5b_global_contagion_robust.py
  run_wave6_robustness.py
  run_wave7_global_trend.py
  run_wave7b_fertility_trend.py
  run_wave7c_demographic_drive.py
  run_wave7d_granger.py
  run_wave8_per_country_granger.py
  run_wave8b_h5_hdemo.py
  run_wave8c_nested_cv.py
  run_wave9_stratified_granger.py
  run_wave10_panel_fe.py
  run_wave11_migration_interaction.py
  run_wave12_forward_look.py
  run_wave12b_market_overlay.py
  run_paper_figures.py
)

if [ -n "${INCLUDE_PARKED:-}" ]; then
  SCRIPTS=(
    fetch_market_data.py
    "${SCRIPTS[@]}"
    run_wave5_global_contagion.py
    run_protest_standalone.py
  )
fi

PASS=0; FAIL=0
for s in "${SCRIPTS[@]}"; do
  echo "=== START $s $(date +%T) ===" | tee -a "$LOG"
  start=$SECONDS
  "$PY" "scripts/$s" >> "$LOG" 2>&1
  rc=$?
  dur=$(( SECONDS - start ))
  echo "=== END $s rc=$rc elapsed=${dur}s ===" | tee -a "$LOG"
  if [ $rc -eq 0 ]; then PASS=$((PASS+1)); else FAIL=$((FAIL+1)); fi
done

echo "ALL DONE $(date +%T) — pass=$PASS fail=$FAIL" | tee -a "$LOG"
[ $FAIL -eq 0 ]
