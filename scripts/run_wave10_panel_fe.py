"""Wave 10 — two-way fixed-effects panel of A on lagged TFR (and reverse).

Motivation: Wave 8 showed the global TFR -> A asymmetry fails per
country; Wave 9 showed it also fails per demographic stratum. The
last formal test before declaring the directional claim falsified is
a two-way FE panel regression that absorbs all between-country
heterogeneity (country FE) and global secular trends (year FE),
leaving only within-country deviations relative to a country's own
mean and the global year mean.

Specifications:
  (1) A_it = sum_k beta_k * TFR_{i,t-k} + alpha_i + lambda_t + eps_it
        for k in 1..6
  (2) reverse: TFR_it = sum_k beta_k * A_{i,t-k} + alpha_i + lambda_t + eps_it
  (3) first-difference variant:
        dA_it = sum_k beta_k * dTFR_{i,t-k} + lambda_t + eps_it
        (country FE absorbed by differencing)

Inference: cluster-robust SE at country level via statsmodels.
F-tests on the joint significance of lag coefficients are the
directional Granger-equivalent in the FE panel.

Output:
  - output/wave10_panel_fe.csv
"""
from pathlib import Path
import json
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

warnings.filterwarnings('ignore')

ROOT = Path(__file__).resolve().parent.parent
RAW  = ROOT / 'data' / 'raw'
PROC = ROOT / 'data' / 'processed'
OUT  = ROOT / 'output'

# ============================================================
# Load A, TFR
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
state = state.merge(tfr, on=['iso3','year'], how='left')

# Optional: load stratum from Wave 9 for stratified panel FE
try:
    reg = pd.read_csv(OUT / 'wave9_stratum_assignments.csv')[['iso3','stratum']]
    state = state.merge(reg, on='iso3', how='left')
except Exception:
    state['stratum'] = 'ALL'

# Restrict to country observations (not regional aggregates)
state = state[state['iso3'].str.len()==3].copy()

# ============================================================
# Build lagged variables
# ============================================================
state = state.sort_values(['iso3','year']).reset_index(drop=True)
for k in range(1, 7):
    state[f'tfr_lag{k}'] = state.groupby('iso3')['tfr'].shift(k)
    state[f'A_lag{k}']   = state.groupby('iso3')['A_combo'].shift(k)

# First differences
state['d_tfr'] = state.groupby('iso3')['tfr'].diff()
state['d_A']   = state.groupby('iso3')['A_combo'].diff()
for k in range(1, 7):
    state[f'd_tfr_lag{k}'] = state.groupby('iso3')['d_tfr'].shift(k)
    state[f'd_A_lag{k}']   = state.groupby('iso3')['d_A'].shift(k)

# ============================================================
# Two-way FE (level): A on lagged TFR + country FE + year FE
# We absorb FE via within-transform (demeaning).
# ============================================================
def two_way_fe_lagged(df, y_col, x_prefix, max_lag=6, label=''):
    cols = [y_col] + [f'{x_prefix}{k}' for k in range(1, max_lag+1)] \
           + ['iso3','year']
    d = df[cols].dropna().copy()
    if len(d) < 200:
        print(f'  [{label}] insufficient n={len(d)}')
        return None
    # Within transform: subtract country mean and year mean (two-way),
    # add grand mean.
    grand = d[[y_col] + [f'{x_prefix}{k}' for k in range(1, max_lag+1)]].mean()
    cmean = d.groupby('iso3')[[y_col] + [f'{x_prefix}{k}' for k in range(1, max_lag+1)]].transform('mean')
    ymean = d.groupby('year')[[y_col] + [f'{x_prefix}{k}' for k in range(1, max_lag+1)]].transform('mean')
    cols_x = [f'{x_prefix}{k}' for k in range(1, max_lag+1)]
    yt = d[y_col] - cmean[y_col] - ymean[y_col] + grand[y_col]
    Xt = d[cols_x] - cmean[cols_x].values - ymean[cols_x].values + grand[cols_x].values
    X = sm.add_constant(Xt)
    m = sm.OLS(yt, X).fit(cov_type='cluster',
                          cov_kwds={'groups': d['iso3'].values})
    # Degrees-of-freedom correction is approximate (Stata reghdfe-style)
    # — sufficient for sign/significance reporting.
    n_clusters = d['iso3'].nunique()
    F_lag = m.f_test(' = '.join(cols_x) + ' = 0' if False else
                      ' = 0, '.join(cols_x) + ' = 0').fvalue
    # Simpler: joint F via wald_test on lag terms
    R = np.zeros((max_lag, X.shape[1]))
    for i, c in enumerate(cols_x):
        R[i, list(X.columns).index(c)] = 1
    wald = m.wald_test(R, use_f=True)
    out = {
        'spec': label, 'n_obs': len(d), 'n_clusters': n_clusters,
        'wald_F': float(np.asarray(wald.fvalue).squeeze()),
        'wald_p': float(np.asarray(wald.pvalue).squeeze()),
        'R2_within': m.rsquared,
    }
    for k in range(1, max_lag+1):
        c = f'{x_prefix}{k}'
        out[f'beta_lag{k}'] = m.params[c]
        out[f'p_lag{k}']    = m.pvalues[c]
    return out

print('='*72)
print('Wave 10 — Two-way FE panel (level, lags 1..6)')
print('='*72)

specs = [
    ('A_combo',  'tfr_lag', 'A_t ~ TFR_{t-k}, k=1..6  (forward: TFR -> A)'),
    ('tfr',      'A_lag',   'TFR_t ~ A_{t-k}, k=1..6  (reverse: A -> TFR)'),
]
results = []
for y_col, x_pre, lbl in specs:
    r = two_way_fe_lagged(state, y_col, x_pre, max_lag=6, label=lbl)
    if r is None: continue
    results.append(r)
    print(f'\n  Spec: {lbl}')
    print(f'    n_obs={r["n_obs"]}  n_clusters={r["n_clusters"]}  R^2_within={r["R2_within"]:.4f}')
    print(f'    Joint Wald F = {r["wald_F"]:.3f}  p = {r["wald_p"]:.4g}')
    for k in range(1,7):
        sig = '***' if r[f'p_lag{k}']<0.001 else '**' if r[f'p_lag{k}']<0.01 else '*' if r[f'p_lag{k}']<0.05 else ('.' if r[f'p_lag{k}']<0.10 else '')
        print(f'    lag {k}: beta = {r[f"beta_lag{k}"]:+.5f}  p = {r[f"p_lag{k}"]:.4f} {sig}')

# ============================================================
# First-difference variant
# ============================================================
print('\n' + '='*72)
print('Wave 10b — First-difference panel (lags 1..6)')
print('='*72)

def fd_panel(df, y_col, x_prefix, max_lag=6, label=''):
    cols = [y_col] + [f'{x_prefix}{k}' for k in range(1, max_lag+1)] \
           + ['iso3','year']
    d = df[cols].dropna().copy()
    if len(d) < 200:
        print(f'  [{label}] insufficient n={len(d)}')
        return None
    # Year FE only (country FE absorbed by FD)
    ymean = d.groupby('year')[[y_col] + [f'{x_prefix}{k}' for k in range(1, max_lag+1)]].transform('mean')
    cols_x = [f'{x_prefix}{k}' for k in range(1, max_lag+1)]
    yt = d[y_col] - ymean[y_col]
    Xt = d[cols_x] - ymean[cols_x].values
    X = sm.add_constant(Xt)
    m = sm.OLS(yt, X).fit(cov_type='cluster',
                          cov_kwds={'groups': d['iso3'].values})
    R = np.zeros((max_lag, X.shape[1]))
    for i, c in enumerate(cols_x):
        R[i, list(X.columns).index(c)] = 1
    wald = m.wald_test(R, use_f=True)
    out = {
        'spec': label, 'n_obs': len(d), 'n_clusters': d['iso3'].nunique(),
        'wald_F': float(np.asarray(wald.fvalue).squeeze()),
        'wald_p': float(np.asarray(wald.pvalue).squeeze()),
        'R2_within': m.rsquared,
    }
    for k in range(1, max_lag+1):
        out[f'beta_lag{k}'] = m.params[f'{x_prefix}{k}']
        out[f'p_lag{k}']    = m.pvalues[f'{x_prefix}{k}']
    return out

fd_specs = [
    ('d_A',   'd_tfr_lag', 'dA_t ~ dTFR_{t-k}, k=1..6  (forward FD)'),
    ('d_tfr', 'd_A_lag',   'dTFR_t ~ dA_{t-k}, k=1..6  (reverse FD)'),
]
for y_col, x_pre, lbl in fd_specs:
    r = fd_panel(state, y_col, x_pre, max_lag=6, label=lbl)
    if r is None: continue
    results.append(r)
    print(f'\n  Spec: {lbl}')
    print(f'    n_obs={r["n_obs"]}  n_clusters={r["n_clusters"]}  R^2_within={r["R2_within"]:.4f}')
    print(f'    Joint Wald F = {r["wald_F"]:.3f}  p = {r["wald_p"]:.4g}')
    for k in range(1,7):
        sig = '***' if r[f'p_lag{k}']<0.001 else '**' if r[f'p_lag{k}']<0.01 else '*' if r[f'p_lag{k}']<0.05 else ('.' if r[f'p_lag{k}']<0.10 else '')
        print(f'    lag {k}: beta = {r[f"beta_lag{k}"]:+.5f}  p = {r[f"p_lag{k}"]:.4f} {sig}')

# ============================================================
# Stratified two-way FE per Wave 9 regime
# ============================================================
print('\n' + '='*72)
print('Wave 10c — Two-way FE within demographic strata (Wave 9 groups)')
print('='*72)
for s in ['EARLY-TRANSITION','LATE-TRANSITION','COMPLETED','ALWAYS-LOW']:
    sub = state[state['stratum']==s]
    if len(sub) < 200: continue
    print(f'\n--- Stratum: {s}  (countries={sub["iso3"].nunique()}) ---')
    for y_col, x_pre, lbl in specs:
        r = two_way_fe_lagged(sub, y_col, x_pre, max_lag=6,
                              label=f'{s}:: {lbl}')
        if r is None: continue
        results.append(r)
        sig = '***' if r['wald_p']<0.001 else '**' if r['wald_p']<0.01 else '*' if r['wald_p']<0.05 else ('.' if r['wald_p']<0.10 else '')
        print(f'  {lbl[:48]:<48}  F={r["wald_F"]:6.2f}  p={r["wald_p"]:.4g} {sig}  n={r["n_obs"]}')
        # short coef summary: sum of lag betas
        s_beta = sum(r[f'beta_lag{k}'] for k in range(1,7))
        print(f'      sum(beta_1..6) = {s_beta:+.5f}')

pd.DataFrame(results).to_csv(OUT / 'wave10_panel_fe.csv', index=False)
print('\n[done]', flush=True)
