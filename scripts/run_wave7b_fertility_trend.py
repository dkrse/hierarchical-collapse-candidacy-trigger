"""Wave 7b — fertility-as-health-proxy: reformulácia globálneho trend testu.

Reframing oproti Wave 7: „zdravie hierarchie" nie je fyzické prežitie
(life expectancy, IMR, stunting — všetky sa zlepšili vďaka medicíne),
ale **demografická vitalita** — schopnosť/ochotu spoločnosti
reprodukovať sa. Pôrodnosť (TFR, CBR) globálne strmo klesá; toto
môže byť skutočným empirickým markerom slabnúcej hierarchickej štruktúry.

Hypotéza:
  Technológia ↑  → fertility ↓ (urbanizácia, opportunity cost, female
  education, precarity, vzdialené od pôvodnej evolúcie) → asymetria ↑.

Test:
  1. Globálne ročné agregáty TFR (total fertility rate, births/woman)
     a CBR (crude birth rate, per 1000) 1960–2023.
  2. Trend test (Mann-Kendall, OLS) — predpovedáme silne klesajúci smer.
  3. Korelácia (TFR) vs (A, drive_filled, patents/M) na year level
     + first-difference (annual).
  4. Triple test: (Δ patents/M) vs (Δ TFR) vs (Δ A).
  5. Decadal table: ako sa globálne fertility, A, a tech menili po dekádach.

Výstup:
  - output/wave7b_fertility_global.csv
  - output/wave7b_fertility_trend_tests.csv
  - output/wave7b_decadal.csv
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
RAW  = ROOT / 'data' / 'raw'
PROC = ROOT / 'data' / 'processed'
OUT  = ROOT / 'output'

# ============================================================
# Load WB indicator
# ============================================================
def load_wb(code):
    fp = RAW / f'{code}.json'
    if not fp.exists(): return pd.DataFrame()
    raw = json.load(open(fp))
    rows = []
    for pg in raw[1:] if isinstance(raw, list) else []:
        if isinstance(pg, list):
            for r in pg:
                if r.get('value') is None: continue
                rows.append({'iso3': r['countryiso3code'],
                             'year': int(r['date']), 'value': float(r['value'])})
    return pd.DataFrame(rows)

tfr = load_wb('SP.DYN.TFRT.IN').rename(columns={'value':'tfr'})
cbr = load_wb('SP.DYN.CBRT.IN').rename(columns={'value':'cbr'})
pop = load_wb('SP.POP.TOTL').rename(columns={'value':'pop'})
pat = load_wb('IP.PAT.RESD').rename(columns={'value':'patents'})
print(f'TFR: {len(tfr)} rows ({tfr.year.min()}–{tfr.year.max()})', flush=True)
print(f'CBR: {len(cbr)} rows', flush=True)

panel = pd.read_csv(PROC / 'state_panel_debt.csv')
qog = pd.read_csv(RAW / 'qog' / 'qog_bas_ts.csv',
                  usecols=['ccodealp','year','vdem_corr'],
                  low_memory=False).rename(columns={'ccodealp':'iso3'})
panel = panel.merge(qog, on=['iso3','year'], how='left')
panel['gamma_filled'] = panel['gamma'].fillna(panel['vdem_corr'])
panel['drive_filled'] = panel['eps']*(1-panel['H']) - panel['kappa']*(1-panel['gamma_filled'])

# ============================================================
# Global annual aggregates
# ============================================================
yearly_rows = []
for yr in range(1960, 2024):
    row = {'year': yr}
    # Population-weighted global TFR + CBR
    for name, ind in [('tfr', tfr), ('cbr', cbr)]:
        m = ind[ind.year == yr].merge(pop[pop.year == yr], on='iso3')
        if len(m) and m['pop'].sum() > 0:
            row[f'{name}_popmean'] = (m['value' if 'value' in m.columns else name]
                                        * m['pop']).sum() / m['pop'].sum() \
                                       if False else (m[name] * m['pop']).sum() / m['pop'].sum()
            row[f'{name}_mean'] = m[name].mean()
            row[f'{name}_n'] = len(m)
        else:
            row[f'{name}_popmean'] = np.nan
            row[f'{name}_mean'] = np.nan
            row[f'{name}_n'] = 0
    # Patents per million
    pm = pat[pat.year == yr].merge(pop[pop.year == yr], on='iso3')
    if len(pm) and pm['pop'].sum() > 0:
        row['patents_per_million'] = pm['patents'].sum() / pm['pop'].sum() * 1e6
    else:
        row['patents_per_million'] = np.nan
    # Structural means from panel
    sub = panel[panel.year == yr]
    for c in ['A','eps','H','kappa','gamma_filled','drive_filled']:
        row[f'{c}_mean']   = sub[c].mean()
        row[f'{c}_median'] = sub[c].median()
    yearly_rows.append(row)

df = pd.DataFrame(yearly_rows)
df.to_csv(OUT / 'wave7b_fertility_global.csv', index=False)
print(f'\nglobal yearly: {df.shape}; '
      f'TFR available {df.tfr_popmean.notna().sum()} years', flush=True)

# ============================================================
# Trend tests
# ============================================================
def mann_kendall(x):
    x = np.asarray(x, dtype=float); x = x[~np.isnan(x)]
    n = len(x)
    if n < 8: return np.nan, np.nan
    s = sum(np.sign(x[i+1:] - x[i]).sum() for i in range(n-1))
    var_s = n*(n-1)*(2*n+5)/18
    if var_s == 0: return 0.0, 1.0
    z = (s - np.sign(s)) / np.sqrt(var_s)
    return float(z), float(2*(1 - stats.norm.cdf(abs(z))))

def ols_slope(years, values):
    m = ~np.isnan(values)
    if m.sum() < 5: return np.nan, np.nan
    sl, _, _, p, _ = stats.linregress(years[m].astype(float), values[m])
    return float(sl), float(p)

print('\n=== GLOBAL TREND TESTS — fertility vs structure ===', flush=True)
tests = []
for col in ['tfr_popmean','cbr_popmean','patents_per_million',
            'A_mean','H_mean','gamma_filled_mean','drive_filled_mean']:
    x = df['year'].values
    y = df[col].values
    mk_z, mk_p = mann_kendall(y)
    sl, sp = ols_slope(x, y)
    vv = df[col].dropna()
    first5 = vv.head(5).mean() if len(vv) >= 5 else np.nan
    last5  = vv.tail(5).mean() if len(vv) >= 5 else np.nan
    tests.append({'series':col,'mk_z':mk_z,'mk_p':mk_p,
                  'ols_slope_per_year':sl,'ols_p':sp,
                  'first5':first5,'last5':last5,
                  'pct_change':100*(last5-first5)/abs(first5) if first5 else np.nan})
df_test = pd.DataFrame(tests)
df_test.to_csv(OUT / 'wave7b_fertility_trend_tests.csv', index=False)
print(df_test.to_string(index=False, float_format=lambda x: f'{x:8.4f}'))

# ============================================================
# Decadal comparison
# ============================================================
print('\n=== DECADAL: fertility, structure, technology ===', flush=True)
df['decade'] = (df.year // 10) * 10
dec = df[df.year >= 1960].groupby('decade').agg({
    'tfr_popmean':'mean','cbr_popmean':'mean','patents_per_million':'mean',
    'A_mean':'mean','H_mean':'mean','gamma_filled_mean':'mean',
    'drive_filled_mean':'mean'
}).round(4)
print(dec.to_string())
dec.to_csv(OUT / 'wave7b_decadal.csv')

# ============================================================
# Cross-series correlations: TFR vs everything
# ============================================================
print('\n=== TFR vs other global series (correlations) ===', flush=True)
for partner in ['patents_per_million','A_mean','gamma_filled_mean','drive_filled_mean']:
    sub = df[['tfr_popmean', partner]].dropna()
    if len(sub) < 10: continue
    pr, pp = stats.pearsonr(sub['tfr_popmean'], sub[partner])
    sr, sp = stats.spearmanr(sub['tfr_popmean'], sub[partner])
    print(f'  TFR vs {partner}: n={len(sub)}  '
          f'pearson r={pr:+.3f} p={pp:.2e}  spearman ρ={sr:+.3f} p={sp:.2e}')

print('\n=== FIRST-DIFFERENCE (annual changes, removes common trend) ===',
      flush=True)
df['dTFR'] = df['tfr_popmean'].diff()
df['dpat'] = np.log10(df['patents_per_million']).diff()
df['dA']   = df['A_mean'].diff()
df['ddrive'] = df['drive_filled_mean'].diff()
for x, y in [('dpat','dTFR'), ('dpat','dA'), ('dTFR','dA'),
             ('dTFR','ddrive')]:
    sub = df[[x,y]].dropna()
    if len(sub) < 8: continue
    pr, pp = stats.pearsonr(sub[x], sub[y])
    sr, sp = stats.spearmanr(sub[x], sub[y])
    print(f'  {x} vs {y}: n={len(sub)}  '
          f'pearson r={pr:+.3f} p={pp:.3f}  spearman ρ={sr:+.3f} p={sp:.3f}')

# ============================================================
# Lagged correlation: does TFR decline LEAD A rise?
# ============================================================
print('\n=== LAGGED: TFR at year t  vs  A at year t+lag ===', flush=True)
df_a = df[['year','tfr_popmean','A_mean']].dropna()
for lag in [0, 5, 10, 15, 20]:
    tfr_t = df_a['tfr_popmean'].values[:len(df_a)-lag] if lag > 0 else df_a['tfr_popmean'].values
    A_t   = df_a['A_mean'].values[lag:] if lag > 0 else df_a['A_mean'].values
    if len(tfr_t) < 10: continue
    pr, pp = stats.pearsonr(tfr_t, A_t)
    print(f'  lag={lag:2d}y: pearson r={pr:+.3f} p={pp:.2e} (n={len(tfr_t)})')

print('\n[done]', flush=True)
