"""Wave 8b — replicate cross-sectional H5 regression with H_demo (TFR/6).

Tests whether the demographic operationalisation of H, which restored
the global dynamic consistency in Wave 7c, also strengthens the
cross-sectional structural regression of §5.1.

Specification:
    A ~ kappa + epsilon + H_var + gamma + year
with cluster-robust SE at country level.

Two H_var variants:
  (a) H_medical (current §5.1, mean of LE/85, 1-IMR/100, 1-stunt/100)
  (b) H_demo    (min(TFR/6, 1))
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

ROOT = Path(__file__).resolve().parent.parent
RAW  = ROOT / 'data' / 'raw'
PROC = ROOT / 'data' / 'processed'
OUT  = ROOT / 'output'

state = pd.read_csv(PROC / 'state_panel.csv')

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
state['H_demo'] = (state['tfr']/6.0).clip(0,1)
state['H_med']  = state['H']

# Load V-Dem-filled gamma (same as paper §5.1)
# Try the augmented file if exists
try:
    aug = pd.read_csv(OUT / 'drive_vdem_augmented.csv')
    if 'gamma_filled' in aug.columns:
        state = state.merge(aug[['iso3','year','gamma_filled']],
                            on=['iso3','year'], how='left')
        state['gamma_use'] = state['gamma_filled'].fillna(state['gamma'])
    else:
        state['gamma_use'] = state['gamma']
except Exception:
    state['gamma_use'] = state['gamma']

def run_reg(H_col, label):
    d = state[['iso3','year','A','eps','H_med','H_demo','kappa','gamma_use']].copy()
    d = d.rename(columns={H_col:'H_var', 'gamma_use':'gamma'})
    d = d.dropna(subset=['A','eps','H_var','kappa','gamma'])
    if len(d) < 100:
        print(f'  {label}: insufficient n={len(d)}')
        return None
    f = 'A ~ kappa + eps + H_var + gamma + year'
    m = smf.ols(f, data=d).fit(cov_type='cluster',
                                cov_kwds={'groups': d['iso3']})
    print(f'\n=== {label}  n={len(d)}  R^2={m.rsquared:.3f} ===')
    for v in ['Intercept','kappa','eps','H_var','gamma','year']:
        if v in m.params:
            b = m.params[v]
            se = m.bse[v]
            p = m.pvalues[v]
            sig = '***' if p<0.001 else '**' if p<0.01 else '*' if p<0.05 else ('.' if p<0.10 else '')
            print(f'  {v:<10} beta={b:+.4f}  se={se:.4f}  p={p:.4f} {sig}')
    return {'label': label, 'n': len(d), 'R2': m.rsquared,
            **{f'b_{v}': m.params.get(v) for v in ['kappa','eps','H_var','gamma','year']},
            **{f'p_{v}': m.pvalues.get(v) for v in ['kappa','eps','H_var','gamma','year']}}

results = []
for H_col, lbl in [('H_med','H_medical (current §5.1)'),
                    ('H_demo','H_demo (TFR/6, Wave 7c)')]:
    r = run_reg(H_col, lbl)
    if r: results.append(r)

# Side-by-side: same-sample comparison (drop where either is missing)
d_both = state[['iso3','year','A','eps','H_med','H_demo','kappa','gamma_use']].dropna()
print(f'\n=== Same-sample comparison, n={len(d_both)} ===')
for H_col, lbl in [('H_med','H_medical'),('H_demo','H_demo')]:
    d = d_both.copy()
    d['H_var'] = d[H_col]
    m = smf.ols('A ~ kappa + eps + H_var + gamma_use + year', data=d)\
        .fit(cov_type='cluster', cov_kwds={'groups': d['iso3']})
    print(f'\n  {lbl}: R^2={m.rsquared:.3f}')
    for v in ['kappa','eps','H_var','gamma_use']:
        b = m.params[v]; se = m.bse[v]; p = m.pvalues[v]
        sig = '***' if p<0.001 else '**' if p<0.01 else '*' if p<0.05 else ('.' if p<0.10 else '')
        print(f'    {v:<10} beta={b:+.4f}  se={se:.4f}  p={p:.4f} {sig}')

pd.DataFrame(results).to_csv(OUT / 'wave8b_h5_hdemo.csv', index=False)
print('\n[done]', flush=True)
