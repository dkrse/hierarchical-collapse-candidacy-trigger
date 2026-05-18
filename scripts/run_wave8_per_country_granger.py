"""Wave 8 — per-country panel Granger TFR -> A.

Replicates the Wave 7d global Granger result country-by-country to test
whether the directional signal TFR -> A is a global aggregation artefact
or a within-country regularity.

Method (per country):
  1. Build annual series of A_mean (mean across Gini/WID variants) and TFR.
  2. First-difference to enforce stationarity.
  3. Granger pairwise F-tests at lags 1..6:
       d_tfr -> d_A   (forward)
       d_A   -> d_tfr (reverse)
  4. Require minimum 25 paired observations after differencing.

Aggregate output:
  - fraction of countries with forward TFR->A significant at p<0.05 and
    p<0.10 at lag 5 and lag 6 (the lags where global signal was strongest)
  - same for reverse direction
  - country-level summary CSV
  - bootstrap CI on the country-level fraction
"""
from pathlib import Path
import json
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

ROOT = Path(__file__).resolve().parent.parent
RAW  = ROOT / 'data' / 'raw'
PROC = ROOT / 'data' / 'processed'
OUT  = ROOT / 'output'

# ============================================================
# Load A and TFR
# ============================================================
state = pd.read_csv(PROC / 'state_panel.csv')
# Add WID-based A
try:
    wid = pd.read_csv(PROC / 'state_panel_wid.csv')
    if 'A_wid' in wid.columns:
        state = state.merge(wid[['iso3','year','A_wid']], on=['iso3','year'], how='left')
    else:
        state['A_wid'] = np.nan
except Exception:
    state['A_wid'] = np.nan

# Combined A: prefer Gini, fallback WID
state['A_combo'] = state['A']
state.loc[state['A_combo'].isna() & state['A_wid'].notna(), 'A_combo'] = \
    state.loc[state['A_combo'].isna() & state['A_wid'].notna(), 'A_wid']

def load_wb(code):
    fp = RAW / f'{code}.json'
    raw = json.load(open(fp))
    rows = []
    for pg in raw[1:] if isinstance(raw, list) else []:
        if isinstance(pg, list):
            for r in pg:
                if r.get('value') is None: continue
                rows.append({'iso3': r['countryiso3code'],
                             'year': int(r['date']),
                             'value': float(r['value'])})
    return pd.DataFrame(rows)

tfr = load_wb('SP.DYN.TFRT.IN').rename(columns={'value':'tfr'})
state = state.merge(tfr, on=['iso3','year'], how='left')

print(f'Panel: {len(state)} rows, '
      f'A_combo non-null: {state["A_combo"].notna().sum()}, '
      f'TFR non-null: {state["tfr"].notna().sum()}')

# ============================================================
# Per-country Granger
# ============================================================
from statsmodels.tsa.stattools import grangercausalitytests

def per_country_granger(g, max_lag=6, min_n=25):
    g = g.sort_values('year').copy()
    g['d_tfr'] = g['tfr'].diff()
    g['d_A']   = g['A_combo'].diff()
    pair_fwd = g[['d_A','d_tfr']].dropna()
    pair_rev = g[['d_tfr','d_A']].dropna()
    if len(pair_fwd) < min_n:
        return None
    out = {'n_obs': len(pair_fwd)}
    for direction, pair in [('fwd', pair_fwd), ('rev', pair_rev)]:
        try:
            res = grangercausalitytests(pair, maxlag=max_lag, verbose=False)
            for lag in range(1, max_lag+1):
                f_stat = res[lag][0]['ssr_ftest'][0]
                f_p    = res[lag][0]['ssr_ftest'][1]
                out[f'{direction}_F_lag{lag}'] = f_stat
                out[f'{direction}_p_lag{lag}'] = f_p
        except Exception:
            return None
    return out

rows = []
for iso3, g in state.groupby('iso3'):
    if g['A_combo'].notna().sum() < 30 or g['tfr'].notna().sum() < 30:
        continue
    res = per_country_granger(g)
    if res is None: continue
    res['iso3'] = iso3
    rows.append(res)

df_g = pd.DataFrame(rows)
print(f'\nCountries tested: {len(df_g)}')

if len(df_g) == 0:
    print('  No countries passed coverage filter; aborting.')
    raise SystemExit

# ============================================================
# Aggregate: fraction significant at each lag
# ============================================================
def frac_sig(col, thr=0.05):
    return (df_g[col] < thr).mean()

print('\n=== FRACTION OF COUNTRIES WITH SIGNIFICANT GRANGER ===')
print(f"{'lag':>4} {'fwd p<.05':>10} {'fwd p<.10':>10} {'rev p<.05':>10} {'rev p<.10':>10}")
agg_rows = []
for lag in range(1,7):
    f5 = frac_sig(f'fwd_p_lag{lag}', 0.05)
    f10 = frac_sig(f'fwd_p_lag{lag}', 0.10)
    r5 = frac_sig(f'rev_p_lag{lag}', 0.05)
    r10 = frac_sig(f'rev_p_lag{lag}', 0.10)
    print(f"{lag:>4} {f5:>10.3f} {f10:>10.3f} {r5:>10.3f} {r10:>10.3f}")
    agg_rows.append({'lag':lag, 'frac_fwd_p05':f5, 'frac_fwd_p10':f10,
                     'frac_rev_p05':r5, 'frac_rev_p10':r10,
                     'n_countries':len(df_g)})

# Bootstrap CI on key statistic: fraction fwd p<0.05 at lag 6
def boot_ci(col, thr=0.05, n_boot=2000, seed=7):
    rng = np.random.default_rng(seed)
    vals = df_g[col].values
    n = len(vals)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        boots.append((vals[idx] < thr).mean())
    return np.percentile(boots, [2.5, 97.5])

print('\n=== BOOTSTRAP 95% CI ON FRACTION SIGNIFICANT ===')
for lag in [5, 6]:
    lo, hi = boot_ci(f'fwd_p_lag{lag}', 0.05)
    print(f'  fwd lag {lag}, p<0.05: 95% CI [{lo:.3f}, {hi:.3f}]')
    lo, hi = boot_ci(f'rev_p_lag{lag}', 0.05)
    print(f'  rev lag {lag}, p<0.05: 95% CI [{lo:.3f}, {hi:.3f}]')

# Binomial test against null fraction = 0.05 (false-positive rate)
from scipy import stats as scs
print('\n=== BINOMIAL TEST: fraction sig > 0.05 expected by chance ===')
for lag in [4, 5, 6]:
    k = int((df_g[f'fwd_p_lag{lag}'] < 0.05).sum())
    n = len(df_g)
    bt = scs.binomtest(k, n, p=0.05, alternative='greater')
    print(f'  fwd lag {lag}: {k}/{n} = {k/n:.3f}  binomial p (vs 5% null) = {bt.pvalue:.4g}')
    k = int((df_g[f'rev_p_lag{lag}'] < 0.05).sum())
    bt = scs.binomtest(k, n, p=0.05, alternative='greater')
    print(f'  rev lag {lag}: {k}/{n} = {k/n:.3f}  binomial p (vs 5% null) = {bt.pvalue:.4g}')

# Save
df_g.to_csv(OUT / 'wave8_per_country_granger.csv', index=False)
pd.DataFrame(agg_rows).to_csv(OUT / 'wave8_aggregate_lag.csv', index=False)

# Top countries with strongest forward signal (lag 6)
top = df_g.nsmallest(20, 'fwd_p_lag6')[['iso3','n_obs','fwd_p_lag5','fwd_p_lag6','rev_p_lag6']]
print('\n=== TOP 20 COUNTRIES BY STRENGTH OF TFR->A AT LAG 6 ===')
print(top.to_string(index=False))

print('\n[done]', flush=True)
