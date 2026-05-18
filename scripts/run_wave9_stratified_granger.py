"""Wave 9 — stratified per-regime Granger.

Hypothesis sharpening after Wave 8: the global TFR -> A directional
asymmetry exists at aggregate scale but does not hold within
arbitrary countries. Wave 9 tests whether it holds within
demographically homogeneous strata, i.e. whether the global signal
is carried by a specific class of countries.

Method:
  1. Classify each country by demographic regime using
     (TFR_early_mean, TFR_late_mean):
        EARLY-TRANSITION  : TFR_late >= 4
        LATE-TRANSITION   : TFR_late in [2.5, 4) and TFR_early > 4
        COMPLETED         : TFR_late < 2.5 and TFR_early > 3.5
        ALWAYS-LOW        : TFR_late < 2.5 and TFR_early <= 3.5
  2. Within each stratum, build the population-weighted MEAN annual
     series of TFR and A_combo (mirroring Wave 7d's global aggregation).
  3. Apply Wave 7d's Granger protocol per stratum: ADF, first-difference,
     pairwise F-test at lags 1..6 forward and reverse.

Output:
  - output/wave9_stratum_assignments.csv
  - output/wave9_stratum_granger.csv
"""
from pathlib import Path
import json
import warnings
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import grangercausalitytests, adfuller

warnings.filterwarnings('ignore')

ROOT = Path(__file__).resolve().parent.parent
RAW  = ROOT / 'data' / 'raw'
PROC = ROOT / 'data' / 'processed'
OUT  = ROOT / 'output'

# ============================================================
# Load A, TFR, population
# ============================================================
state = pd.read_csv(PROC / 'state_panel.csv')
try:
    wid = pd.read_csv(PROC / 'state_panel_wid.csv')
    if 'A_wid' in wid.columns:
        state = state.merge(wid[['iso3','year','A_wid']], on=['iso3','year'], how='left')
    else:
        state['A_wid'] = np.nan
except Exception:
    state['A_wid'] = np.nan
state['A_combo'] = state['A']
state.loc[state['A_combo'].isna() & state['A_wid'].notna(), 'A_combo'] = \
    state.loc[state['A_combo'].isna() & state['A_wid'].notna(), 'A_wid']

def load_wb(code):
    raw = json.load(open(RAW / f'{code}.json'))
    rows = []
    for pg in raw[1:]:
        if isinstance(pg, list):
            for r in pg:
                if r.get('value') is None: continue
                rows.append({'iso3': r['countryiso3code'],
                             'year': int(r['date']), 'value': float(r['value'])})
    return pd.DataFrame(rows)

tfr = load_wb('SP.DYN.TFRT.IN').rename(columns={'value':'tfr'})
pop = load_wb('SP.POP.TOTL').rename(columns={'value':'pop'})
state = state.merge(tfr, on=['iso3','year'], how='left')
state = state.merge(pop, on=['iso3','year'], how='left')

# ============================================================
# Classify regimes by TFR_early vs TFR_late
# ============================================================
early = state.query('1960 <= year <= 1970').groupby('iso3')['tfr'].mean()
late  = state.query('2015 <= year <= 2023').groupby('iso3')['tfr'].mean()
regime = pd.concat([early, late], axis=1)
regime.columns = ['tfr_early','tfr_late']
regime = regime.dropna()

def classify(row):
    e, l = row['tfr_early'], row['tfr_late']
    if l >= 4.0:                       return 'EARLY-TRANSITION'
    if l >= 2.5 and e > 4.0:           return 'LATE-TRANSITION'
    if l < 2.5 and e > 3.5:            return 'COMPLETED'
    if l < 2.5 and e <= 3.5:           return 'ALWAYS-LOW'
    return 'OTHER'

regime['stratum'] = regime.apply(classify, axis=1)
regime = regime.reset_index()
print('=== STRATUM SIZES ===')
print(regime['stratum'].value_counts())

# Country list per stratum (for diagnostics)
for s in sorted(regime['stratum'].unique()):
    members = regime[regime['stratum']==s]['iso3'].tolist()
    print(f'\n  {s} (n={len(members)}): {", ".join(members[:25])}'
          + ('...' if len(members)>25 else ''))

regime.to_csv(OUT / 'wave9_stratum_assignments.csv', index=False)

# Merge stratum back into state
state = state.merge(regime[['iso3','stratum']], on='iso3', how='left')

# ============================================================
# Population-weighted mean per stratum per year
# ============================================================
def pop_weighted_mean(g, val_col):
    d = g[[val_col,'pop']].dropna()
    if len(d) == 0 or d['pop'].sum() == 0: return np.nan
    return (d[val_col] * d['pop']).sum() / d['pop'].sum()

agg_rows = []
for (s, yr), g in state.groupby(['stratum','year']):
    if s == 'OTHER' or pd.isna(s): continue
    agg_rows.append({
        'stratum': s, 'year': yr,
        'tfr_mean': pop_weighted_mean(g, 'tfr'),
        'A_mean':   pop_weighted_mean(g, 'A_combo'),
        'n_countries': g[['tfr','A_combo']].dropna().shape[0],
    })
agg = pd.DataFrame(agg_rows).sort_values(['stratum','year'])

# ============================================================
# Per-stratum Granger
# ============================================================
def stratum_granger(sub, max_lag=6):
    sub = sub.sort_values('year').copy()
    sub['d_tfr'] = sub['tfr_mean'].diff()
    sub['d_A']   = sub['A_mean'].diff()
    pair_fwd = sub[['d_A','d_tfr']].dropna()
    pair_rev = sub[['d_tfr','d_A']].dropna()
    if len(pair_fwd) < 25: return None
    out = {'n_obs': len(pair_fwd)}
    for direction, pair in [('fwd', pair_fwd), ('rev', pair_rev)]:
        try:
            res = grangercausalitytests(pair, maxlag=max_lag, verbose=False)
            for lag in range(1, max_lag+1):
                out[f'{direction}_F_lag{lag}'] = res[lag][0]['ssr_ftest'][0]
                out[f'{direction}_p_lag{lag}'] = res[lag][0]['ssr_ftest'][1]
        except Exception as e:
            print(f'  granger error: {e}')
            return None
    return out

print('\n=== PER-STRATUM GRANGER (population-weighted mean series) ===')
print(f'{"stratum":<18} {"n":>4}  '
      f'{"fwd-best-lag":>14}  {"fwd-best-p":>11}  '
      f'{"rev-best-lag":>14}  {"rev-best-p":>11}')
stratum_rows = []
for s in sorted(agg['stratum'].unique()):
    sub = agg[agg['stratum']==s]
    res = stratum_granger(sub)
    if res is None:
        print(f'  {s:<18} insufficient n')
        continue
    fwd_ps = [(lag, res[f'fwd_p_lag{lag}']) for lag in range(1,7)]
    rev_ps = [(lag, res[f'rev_p_lag{lag}']) for lag in range(1,7)]
    fwd_best = min(fwd_ps, key=lambda x: x[1])
    rev_best = min(rev_ps, key=lambda x: x[1])
    fsig = '***' if fwd_best[1]<0.001 else '**' if fwd_best[1]<0.01 else '*' if fwd_best[1]<0.05 else ('.' if fwd_best[1]<0.10 else '')
    rsig = '***' if rev_best[1]<0.001 else '**' if rev_best[1]<0.01 else '*' if rev_best[1]<0.05 else ('.' if rev_best[1]<0.10 else '')
    print(f'  {s:<18} {res["n_obs"]:>4}  '
          f'lag {fwd_best[0]:>2} F={res[f"fwd_F_lag{fwd_best[0]}"]:.2f}  '
          f'p={fwd_best[1]:.4f} {fsig:<3}  '
          f'lag {rev_best[0]:>2} F={res[f"rev_F_lag{rev_best[0]}"]:.2f}  '
          f'p={rev_best[1]:.4f} {rsig}')
    row = {'stratum': s, **res}
    stratum_rows.append(row)

# Full lag-by-lag table
print('\n=== FULL LAG TABLE (fwd TFR -> A) ===')
print(f'{"stratum":<18} ' + ''.join([f'lag{l:>2}    ' for l in range(1,7)]))
for r in stratum_rows:
    cells = ' '.join([f'{r[f"fwd_p_lag{l}"]:.3f}{"*" if r[f"fwd_p_lag{l}"]<0.05 else " "}'
                       for l in range(1,7)])
    print(f'  {r["stratum"]:<18} {cells}')

print('\n=== FULL LAG TABLE (rev A -> TFR) ===')
print(f'{"stratum":<18} ' + ''.join([f'lag{l:>2}    ' for l in range(1,7)]))
for r in stratum_rows:
    cells = ' '.join([f'{r[f"rev_p_lag{l}"]:.3f}{"*" if r[f"rev_p_lag{l}"]<0.05 else " "}'
                       for l in range(1,7)])
    print(f'  {r["stratum"]:<18} {cells}')

pd.DataFrame(stratum_rows).to_csv(OUT / 'wave9_stratum_granger.csv', index=False)
agg.to_csv(OUT / 'wave9_stratum_series.csv', index=False)

# ============================================================
# Bonus: compare stratum slopes to global Wave 7d
# ============================================================
print('\n=== STRATUM TFR AND A TRENDS (decadal change) ===')
for s in sorted(agg['stratum'].unique()):
    sub = agg[agg['stratum']==s]
    tfr_60s = sub[sub['year'].between(1960,1969)]['tfr_mean'].mean()
    tfr_10s = sub[sub['year'].between(2010,2019)]['tfr_mean'].mean()
    a_60s   = sub[sub['year'].between(1960,1969)]['A_mean'].mean()
    a_10s   = sub[sub['year'].between(2010,2019)]['A_mean'].mean()
    print(f'  {s:<18}  TFR: {tfr_60s:.2f} -> {tfr_10s:.2f}    A: {a_60s:.3f} -> {a_10s:.3f}')

print('\n[done]', flush=True)
