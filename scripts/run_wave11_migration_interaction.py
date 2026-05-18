"""Wave 11 — migration-mediated selection-pool interaction test.

Hypothesis (sharpened after Wave 8-10): the local within-country
TFR -> A signal was null because hierarchy positions in open
hierarchies are filled from the global pool via migration; only
closed hierarchies should show a local TFR -> A coupling.

Test specification:
    A_it = sum_k beta_k * TFR_{i,t-k}
         + sum_k gamma_k * TFR_{i,t-k} * Openness_i
         + alpha_i + lambda_t + eps_it

where Openness_i = country-mean of international migrant stock as
% of population (WB SM.POP.TOTL.ZS). If the global-pool hypothesis
is correct: gamma < 0 (openness weakens the TFR->A coupling).
Sum(beta) > 0 in closed countries; sum(beta + gamma) ~ 0 in open.

Also estimate the panel separately on the bottom- and top-tercile
openness subsamples for clarity.

Output: output/wave11_migration_interaction.csv
"""
from pathlib import Path
import json
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm

warnings.filterwarnings('ignore')

ROOT = Path(__file__).resolve().parent.parent
RAW  = ROOT / 'data' / 'raw'
PROC = ROOT / 'data' / 'processed'
OUT  = ROOT / 'output'

# ============================================================
# Load A, TFR, migrant stock
# ============================================================
state = pd.read_csv(PROC / 'state_panel.csv')
try:
    wid = pd.read_csv(PROC / 'state_panel_wid.csv')
    if 'A_wid' in wid.columns:
        state = state.merge(wid[['iso3','year','A_wid']],
                            on=['iso3','year'], how='left')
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
                             'year': int(r['date']),
                             'value': float(r['value'])})
    return pd.DataFrame(rows)

tfr = load_wb('SP.DYN.TFRT.IN').rename(columns={'value':'tfr'})
mig = load_wb('SM.POP.TOTL.ZS').rename(columns={'value':'migrant_share'})

state = state.merge(tfr, on=['iso3','year'], how='left')
state = state.merge(mig, on=['iso3','year'], how='left')
state = state[state['iso3'].str.len()==3].copy()

# Migrant share is decennial in WB; forward-fill within country
state = state.sort_values(['iso3','year'])
state['migrant_share'] = state.groupby('iso3')['migrant_share']\
                              .transform(lambda s: s.ffill().bfill())

# Openness = country-mean of migrant share (cross-sectional summary)
openness = state.groupby('iso3')['migrant_share'].mean()
print('Openness distribution (% migrant stock, country-means):')
print(f'  min={openness.min():.2f}  Q1={openness.quantile(.25):.2f}  '
      f'median={openness.quantile(.5):.2f}  Q3={openness.quantile(.75):.2f}  '
      f'max={openness.max():.2f}  n={openness.notna().sum()}')
print('\n  Top-10 most open (highest migrant share):')
print(openness.nlargest(10).to_string())
print('\n  Bottom-10 most closed (lowest migrant share):')
print(openness.nsmallest(10).to_string())

# Tag tercile
terciles = openness.quantile([1/3, 2/3]).values
def tag(v):
    if pd.isna(v): return None
    if v <= terciles[0]: return 'CLOSED'
    if v >= terciles[1]: return 'OPEN'
    return 'MID'
state['openness_tag'] = state['iso3'].map(openness).map(tag)
state['openness_mean'] = state['iso3'].map(openness)
print(f'\nTercile cutoffs: {terciles[0]:.2f} / {terciles[1]:.2f}')
print(state.groupby('openness_tag', dropna=False)['iso3'].nunique())

# ============================================================
# Build lags + first differences
# ============================================================
state = state.sort_values(['iso3','year']).reset_index(drop=True)
state['d_tfr'] = state.groupby('iso3')['tfr'].diff()
state['d_A']   = state.groupby('iso3')['A_combo'].diff()
for k in range(1, 7):
    state[f'd_tfr_lag{k}'] = state.groupby('iso3')['d_tfr'].shift(k)

# ============================================================
# FD panel by openness subgroup (replicating Wave 10 within each)
# ============================================================
def fd_panel(d, y='d_A', lag_pre='d_tfr_lag', max_lag=6):
    cols = [y] + [f'{lag_pre}{k}' for k in range(1, max_lag+1)] + ['iso3','year']
    d = d[cols].dropna()
    if len(d) < 200: return None
    cols_x = [f'{lag_pre}{k}' for k in range(1, max_lag+1)]
    ymean = d.groupby('year')[[y]+cols_x].transform('mean')
    yt = d[y] - ymean[y]
    Xt = d[cols_x] - ymean[cols_x].values
    X = sm.add_constant(Xt)
    m = sm.OLS(yt, X).fit(cov_type='cluster',
                          cov_kwds={'groups': d['iso3'].values})
    R = np.zeros((max_lag, X.shape[1]))
    for i, c in enumerate(cols_x):
        R[i, list(X.columns).index(c)] = 1
    wald = m.wald_test(R, use_f=True)
    out = {
        'n_obs': len(d), 'n_clusters': d['iso3'].nunique(),
        'wald_F': float(np.asarray(wald.fvalue).squeeze()),
        'wald_p': float(np.asarray(wald.pvalue).squeeze()),
        'sum_beta': sum(m.params[c] for c in cols_x),
    }
    for k in range(1, max_lag+1):
        out[f'beta_lag{k}'] = m.params[cols_x[k-1]]
        out[f'p_lag{k}']    = m.pvalues[cols_x[k-1]]
    return out

print('\n' + '='*72)
print('Wave 11 — FD panel by openness tercile (dA on lagged dTFR)')
print('='*72)
results = []
for tag in ['CLOSED','MID','OPEN']:
    sub = state[state['openness_tag']==tag]
    r = fd_panel(sub)
    if r is None: continue
    r['openness_tag'] = tag
    r['openness_median'] = sub['openness_mean'].median()
    results.append(r)
    sig = '***' if r['wald_p']<0.001 else '**' if r['wald_p']<0.01 else '*' if r['wald_p']<0.05 else ('.' if r['wald_p']<0.10 else '')
    print(f'\n  {tag} (median openness {r["openness_median"]:.2f}%)  '
          f'n={r["n_obs"]}  countries={r["n_clusters"]}')
    print(f'    joint Wald F={r["wald_F"]:.3f}  p={r["wald_p"]:.4f} {sig}')
    print(f'    sum(beta_1..6) = {r["sum_beta"]:+.5f}')
    for k in range(1,7):
        s = '***' if r[f'p_lag{k}']<0.001 else '**' if r[f'p_lag{k}']<0.01 else '*' if r[f'p_lag{k}']<0.05 else ('.' if r[f'p_lag{k}']<0.10 else '')
        print(f'      lag {k}: beta={r[f"beta_lag{k}"]:+.5f}  p={r[f"p_lag{k}"]:.4f} {s}')

# ============================================================
# Single regression with interaction terms
# ============================================================
print('\n' + '='*72)
print('Wave 11b — Interaction model (full panel, openness-interacted lags)')
print('='*72)
d = state[['iso3','year','d_A','openness_mean'] +
          [f'd_tfr_lag{k}' for k in range(1,7)]].dropna()
print(f'  n_obs={len(d)}  countries={d["iso3"].nunique()}')

# Year FE via demeaning
cols_x  = [f'd_tfr_lag{k}' for k in range(1,7)]
cols_ix = [f'inter_lag{k}'  for k in range(1,7)]
# Center openness for interpretability
op_mean = d['openness_mean'].mean()
d['op_c'] = d['openness_mean'] - op_mean
for k in range(1,7):
    d[f'inter_lag{k}'] = d[f'd_tfr_lag{k}'] * d['op_c']

all_x = cols_x + cols_ix
ymean = d.groupby('year')[['d_A'] + all_x].transform('mean')
yt = d['d_A'] - ymean['d_A']
Xt = d[all_x] - ymean[all_x].values
X = sm.add_constant(Xt)
m = sm.OLS(yt, X).fit(cov_type='cluster',
                      cov_kwds={'groups': d['iso3'].values})

# Two joint tests
# 1) main lags (beta)
R1 = np.zeros((6, X.shape[1]))
for i, c in enumerate(cols_x):
    R1[i, list(X.columns).index(c)] = 1
w1 = m.wald_test(R1, use_f=True)
print(f'\n  Joint Wald on main TFR lags (beta_1..6):  '
      f'F={float(np.asarray(w1.fvalue).squeeze()):.3f}  '
      f'p={float(np.asarray(w1.pvalue).squeeze()):.4f}')

# 2) interaction lags (gamma)
R2 = np.zeros((6, X.shape[1]))
for i, c in enumerate(cols_ix):
    R2[i, list(X.columns).index(c)] = 1
w2 = m.wald_test(R2, use_f=True)
print(f'  Joint Wald on interaction TFR*Openness (gamma_1..6):  '
      f'F={float(np.asarray(w2.fvalue).squeeze()):.3f}  '
      f'p={float(np.asarray(w2.pvalue).squeeze()):.4f}')

print('\n  Per-lag betas (main) and gammas (interaction):')
for k in range(1,7):
    b = m.params[f'd_tfr_lag{k}']; bp = m.pvalues[f'd_tfr_lag{k}']
    g = m.params[f'inter_lag{k}']; gp = m.pvalues[f'inter_lag{k}']
    bs = '***' if bp<0.001 else '**' if bp<0.01 else '*' if bp<0.05 else ('.' if bp<0.10 else '')
    gs = '***' if gp<0.001 else '**' if gp<0.01 else '*' if gp<0.05 else ('.' if gp<0.10 else '')
    print(f'    lag {k}: beta={b:+.5f} ({bp:.4f}){bs:3}  '
          f'gamma={g:+.6f} ({gp:.4f}){gs}')

# Summary: at closed (op=Q1) vs open (op=Q3), implied sum(beta + gamma*op_c)
q1 = state.groupby('iso3')['migrant_share'].mean().quantile(.25) - op_mean
q3 = state.groupby('iso3')['migrant_share'].mean().quantile(.75) - op_mean
sum_beta = sum(m.params[c] for c in cols_x)
sum_gamma = sum(m.params[c] for c in cols_ix)
print(f'\n  Implied total slope sum(beta+gamma*op_c):')
print(f'    Closed (op_c={q1:+.2f}): {sum_beta + sum_gamma*q1:+.5f}')
print(f'    Open   (op_c={q3:+.2f}): {sum_beta + sum_gamma*q3:+.5f}')

# Save
pd.DataFrame(results).to_csv(OUT / 'wave11_subsample_panels.csv', index=False)
rows_inter = [{'lag': k,
               'beta_main': m.params[f'd_tfr_lag{k}'],
               'p_main':    m.pvalues[f'd_tfr_lag{k}'],
               'gamma_interaction': m.params[f'inter_lag{k}'],
               'p_interaction':     m.pvalues[f'inter_lag{k}']}
              for k in range(1,7)]
pd.DataFrame(rows_inter).to_csv(OUT / 'wave11_interaction_model.csv', index=False)

print('\n[done]', flush=True)
