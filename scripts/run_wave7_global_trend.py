"""Wave 7 — global time-trend test of the technology-vs-evolution hypothesis.

Predpoklad: technológia výrazne predbieha evolúciu → zdravie hierarchickej
štruktúry slabne, narastá asymetria. **Globálne v čase**, nie per-country
(per-country falsifikácia je v A.2, draft §A.2).

Metóda:
  1. Globálny ročný agregát každého štruktúrneho indikátora — unweighted
     mean across all countries with data + population-weighted variant.
  2. Trend test: Mann–Kendall (rank-based, robust k outlierom) +
     OLS slope (signed).
  3. Technologické proxy globálne agregované:
       v_T:  log10(global patents per million) growth
       v_E:  global secondary-enrolment growth
       v_E2: global life-expectancy growth (alternative)
  4. Cross-decade comparison: pre 1960s, 70s, ..., 2010s, 2020s
     medián každého indikátora; t-test trendu naprieč dekádami.
  5. Pearson + Spearman korelácia (v_T - v_E) vs (Δ A, Δ H, Δ drive)
     na year-pair úrovni — to je primárny test hypotézy.

Indikátory: A, eps, H, kappa, gamma_filled, drive_filled.

Výstup:
  - output/wave7_global_yearly.csv
  - output/wave7_trend_tests.csv
  - output/wave7_decadal.csv
  - output/wave7_tech_evol_global.csv
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
RAW  = ROOT / 'data' / 'raw'
PROC = ROOT / 'data' / 'processed'
OUT  = ROOT / 'output'

# ============================================================
panel = pd.read_csv(PROC / 'state_panel_debt.csv')
qog = pd.read_csv(RAW / 'qog' / 'qog_bas_ts.csv',
                  usecols=['ccodealp','year','vdem_corr'],
                  low_memory=False).rename(columns={'ccodealp':'iso3'})
panel = panel.merge(qog, on=['iso3','year'], how='left')
panel['gamma_filled'] = panel['gamma'].fillna(panel['vdem_corr'])
panel['drive_filled'] = panel['eps']*(1-panel['H']) - panel['kappa']*(1-panel['gamma_filled'])

# Optional: load population for weighted means
try:
    import json
    pop_raw = json.load(open(RAW / 'SP.POP.TOTL.json'))
    pop_rows = []
    for pg in pop_raw[1:] if isinstance(pop_raw, list) else []:
        if isinstance(pg, list):
            for r in pg:
                if r.get('value') is None: continue
                pop_rows.append({'iso3': r['countryiso3code'],
                                 'year': int(r['date']),
                                 'pop': float(r['value'])})
    pop = pd.DataFrame(pop_rows)
    panel = panel.merge(pop, on=['iso3','year'], how='left')
    has_pop = True
    print(f'population merged: {pop.shape}', flush=True)
except Exception as e:
    print(f'population load failed: {e}; using unweighted means only', flush=True)
    has_pop = False
    panel['pop'] = np.nan

INDICATORS = ['A','eps','H','kappa','gamma_filled','drive_filled']

# ============================================================
# Global yearly aggregates
# ============================================================
yearly = []
for yr, sub in panel.groupby('year'):
    row = {'year': int(yr), 'n_countries': sub[INDICATORS].notna().any(axis=1).sum()}
    for c in INDICATORS:
        v = sub[c].dropna()
        row[f'{c}_n']        = len(v)
        row[f'{c}_mean']     = float(v.mean()) if len(v) else np.nan
        row[f'{c}_median']   = float(v.median()) if len(v) else np.nan
        row[f'{c}_p25']      = float(v.quantile(0.25)) if len(v) else np.nan
        row[f'{c}_p75']      = float(v.quantile(0.75)) if len(v) else np.nan
        # Population-weighted mean
        if has_pop:
            sub_v = sub[[c, 'pop']].dropna()
            if len(sub_v) and sub_v['pop'].sum() > 0:
                row[f'{c}_popmean'] = float((sub_v[c]*sub_v['pop']).sum()/sub_v['pop'].sum())
            else:
                row[f'{c}_popmean'] = np.nan
    yearly.append(row)
df_year = pd.DataFrame(yearly).sort_values('year').reset_index(drop=True)
df_year.to_csv(OUT / 'wave7_global_yearly.csv', index=False)
print(f'\nyearly: {df_year.shape}; years {df_year.year.min()}–{df_year.year.max()}', flush=True)

# Restrict to years with reasonable sample (≥40 countries with γ_filled)
df_year_solid = df_year[df_year.gamma_filled_n >= 40].copy()
print(f'  solid coverage years (γ_filled n≥40): {len(df_year_solid)} '
      f'({df_year_solid.year.min()}–{df_year_solid.year.max()})')

# ============================================================
# Trend tests
# ============================================================
def mann_kendall(x):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n < 8: return np.nan, np.nan
    s = 0
    for i in range(n-1):
        s += np.sum(np.sign(x[i+1:] - x[i]))
    # Variance (no ties correction; tiny error)
    var_s = n*(n-1)*(2*n+5)/18
    if var_s == 0: return 0.0, 1.0
    z = (s - np.sign(s)) / np.sqrt(var_s)
    p = 2*(1 - stats.norm.cdf(abs(z)))
    return float(z), float(p)

def ols_slope(years, values):
    m = ~np.isnan(values)
    if m.sum() < 5: return np.nan, np.nan
    y = years[m].astype(float); v = values[m]
    slope, intercept, r, p, se = stats.linregress(y, v)
    return float(slope), float(p)

print('\n=== TREND TESTS — global mean (1960–2023, solid coverage) ===', flush=True)
trend_rows = []
for c in INDICATORS:
    for variant in ['mean','median'] + (['popmean'] if has_pop else []):
        col = f'{c}_{variant}'
        if col not in df_year_solid.columns: continue
        x = df_year_solid['year'].values
        y = df_year_solid[col].values
        mk_z, mk_p = mann_kendall(y)
        ols_s, ols_p = ols_slope(x, y)
        # Total change estimate (1960 vs 2020-ish)
        start = df_year_solid.head(5)[col].mean()
        end   = df_year_solid.tail(5)[col].mean()
        trend_rows.append({'indicator': c, 'variant': variant,
                           'mk_z': mk_z, 'mk_p': mk_p,
                           'ols_slope_per_year': ols_s, 'ols_p': ols_p,
                           'first5_mean': start, 'last5_mean': end,
                           'total_change': end - start,
                           'pct_change': 100*(end-start)/abs(start) if start else np.nan})
df_trend = pd.DataFrame(trend_rows)
df_trend.to_csv(OUT / 'wave7_trend_tests.csv', index=False)
print(df_trend[df_trend.variant=='mean'][
    ['indicator','mk_z','mk_p','ols_slope_per_year','ols_p',
     'first5_mean','last5_mean','total_change','pct_change']
].to_string(index=False, float_format=lambda x: f'{x:7.4f}'))

# ============================================================
# Decadal comparison
# ============================================================
print('\n=== DECADAL MEANS ===', flush=True)
panel['decade'] = (panel.year // 10) * 10
dec_rows = []
for dec, sub in panel.groupby('decade'):
    if dec < 1960 or dec >= 2030: continue
    row = {'decade': int(dec), 'n_country_years': len(sub)}
    for c in INDICATORS:
        v = sub[c].dropna()
        row[f'{c}_median'] = float(v.median()) if len(v) else np.nan
        row[f'{c}_n'] = len(v)
    dec_rows.append(row)
df_dec = pd.DataFrame(dec_rows)
df_dec.to_csv(OUT / 'wave7_decadal.csv', index=False)
key_cols = ['decade','A_median','eps_median','H_median','kappa_median','gamma_filled_median','drive_filled_median']
print(df_dec[key_cols].to_string(index=False, float_format=lambda x: f'{x:7.4f}'))

# ============================================================
# Technology vs evolution global series
# ============================================================
print('\n=== TECHNOLOGY vs EVOLUTION GLOBAL ===', flush=True)
import json
def load_wb(code):
    fp = RAW / f'{code}.json'
    if not fp.exists():
        return None
    raw = json.load(open(fp))
    rows = []
    for pg in raw[1:] if isinstance(raw, list) else []:
        if isinstance(pg, list):
            for r in pg:
                if r.get('value') is None: continue
                rows.append({'iso3': r['countryiso3code'],
                             'year': int(r['date']), 'value': float(r['value'])})
    return pd.DataFrame(rows)

patents = load_wb('IP.PAT.RESD')
sec_enrol = load_wb('SE.SEC.ENRR')
pop_df = load_wb('SP.POP.TOTL')

# Compute global per-year: total patents / total population, mean enrolment
tech_rows = []
years_to_test = range(1980, 2022)
for yr in years_to_test:
    pat_yr = patents[patents.year == yr] if patents is not None else pd.DataFrame()
    pop_yr = pop_df[pop_df.year == yr] if pop_df is not None else pd.DataFrame()
    enr_yr = sec_enrol[sec_enrol.year == yr] if sec_enrol is not None else pd.DataFrame()
    le_yr = pd.read_csv(PROC / 'state_panel.csv')
    le_yr = le_yr[le_yr.year == yr]  # placeholder; H_median used instead

    # Global patents per million (sum patents / sum population) × 1e6
    merged = pat_yr.merge(pop_yr, on='iso3', suffixes=('_pat','_pop'))
    total_pat = merged.value_pat.sum() if len(merged) else np.nan
    total_pop = merged.value_pop.sum() if len(merged) else np.nan
    pat_per_mil = (total_pat / total_pop * 1e6) if total_pop and total_pop > 0 else np.nan

    # Mean secondary enrolment (unweighted across countries with data)
    sec_mean = enr_yr.value.mean() if len(enr_yr) else np.nan

    tech_rows.append({'year': yr, 'patents_per_million': pat_per_mil,
                      'sec_enrol_mean': sec_mean,
                      'n_pat_countries': len(merged), 'n_enr_countries': len(enr_yr)})
df_tech = pd.DataFrame(tech_rows)

# Merge with global structural means
df_tech = df_tech.merge(df_year[['year','A_mean','H_mean','drive_filled_mean',
                                   'A_median','H_median','drive_filled_median']],
                          on='year', how='left')

# Compute v_T, v_E (annual log/level growth)
df_tech['v_T'] = np.log10(df_tech['patents_per_million']).diff()
df_tech['v_E'] = df_tech['sec_enrol_mean'].diff() / 100.0
df_tech['gap'] = df_tech['v_T'] - df_tech['v_E']
df_tech['dA']      = df_tech['A_mean'].diff()
df_tech['dH']      = df_tech['H_mean'].diff()
df_tech['ddrive']  = df_tech['drive_filled_mean'].diff()
df_tech.to_csv(OUT / 'wave7_tech_evol_global.csv', index=False)
print(f'  tech-evol series: {df_tech.shape}; '
      f'patents available {df_tech.patents_per_million.notna().sum()} years')

# Correlation tests
print('\n=== TECH-EVOL GAP vs ΔA / ΔH / Δdrive (Pearson + Spearman) ===')
for target in ['dA','dH','ddrive']:
    pairs = df_tech[['gap', target]].dropna()
    if len(pairs) < 8: continue
    pr, pp = stats.pearsonr(pairs['gap'], pairs[target])
    sr, sp = stats.spearmanr(pairs['gap'], pairs[target])
    print(f'  gap vs {target}: n={len(pairs)}  '
          f'pearson r={pr:+.3f} p={pp:.3f}  spearman ρ={sr:+.3f} p={sp:.3f}')

# Also: levels-vs-levels test (does HIGH v_T era have HIGH global A?)
print('\n=== LEVEL CORRELATIONS (patents/M vs global A, etc.) ===')
for x_col in ['patents_per_million']:
    for y_col in ['A_mean','H_mean','drive_filled_mean']:
        pairs = df_tech[[x_col, y_col]].dropna()
        if len(pairs) < 10: continue
        pr, pp = stats.pearsonr(pairs[x_col], pairs[y_col])
        sr, sp = stats.spearmanr(pairs[x_col], pairs[y_col])
        print(f'  {x_col} vs {y_col}: n={len(pairs)}  '
              f'pearson r={pr:+.3f} p={pp:.2e}  spearman ρ={sr:+.3f} p={sp:.2e}')

print('\n[done]', flush=True)
