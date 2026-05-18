"""Wave 7d — Granger causality between global TFR (and H_demo, D_demo) and A.

Cieľ: po level korelácii (Wave 7c, r=+0.77 D_demo↔A, lagged peak 5y)
testovať či demografické premenné **Granger-spôsobujú** A (a/alebo naopak).
Granger nedokáže kauzalitu vo filozofickom zmysle — testuje, či minulé
hodnoty X zlepšujú predikciu Y nad rámec minulých hodnôt Y samotného.

Metóda:
  1. Stacionarita (ADF test). Hladiny sú trendovo nestacionárne →
     first-differencing (Δseries).
  2. Lag selection: AIC + BIC pre VAR(p) na (Δlnpatents, ΔTFR, ΔA).
  3. Granger pairwise F-test pre niekoľko lag-ov:
       (a) ΔTFR → ΔA  (testuje hypotézu)
       (b) ΔA → ΔTFR  (reverzný)
       (c) Δpatents → ΔTFR  (kompletizuje reťaz)
       (d) ΔD_demo → ΔA
  4. VAR(p) impulse response — voliteľné, ak je signál v Grangerovi.

Výstup:
  - output/wave7d_granger.csv
"""
from pathlib import Path
import json
import warnings
import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings('ignore')

ROOT = Path(__file__).resolve().parent.parent
RAW  = ROOT / 'data' / 'raw'
PROC = ROOT / 'data' / 'processed'
OUT  = ROOT / 'output'

df = pd.read_csv(OUT / 'wave7c_demographic_drive.csv')

# Add patents per million via WB cache + state panel info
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

pop = load_wb('SP.POP.TOTL').rename(columns={'value':'pop'})
pat = load_wb('IP.PAT.RESD').rename(columns={'value':'pat'})

# Reconstruct global patents/M per year
pm_rows = []
for yr in range(1960, 2024):
    p = pat[pat.year==yr].merge(pop[pop.year==yr], on='iso3')
    if len(p) and p['pop'].sum()>0:
        pm_rows.append({'year':yr, 'patents_per_million': p['pat'].sum()/p['pop'].sum()*1e6})
    else:
        pm_rows.append({'year':yr, 'patents_per_million': np.nan})
df = df.merge(pd.DataFrame(pm_rows), on='year', how='left')

print('Series available (n):')
for c in ['tfr_popmean','H_demo','drive_demo','drive_filled_mean','A_mean','patents_per_million']:
    print(f'  {c}: {df[c].notna().sum()} years')

# ============================================================
# Stationarity (ADF) via statsmodels
# ============================================================
from statsmodels.tsa.stattools import adfuller, grangercausalitytests
from statsmodels.tsa.api import VAR

def adf(x, label):
    x = pd.Series(x).dropna()
    if len(x) < 12: return
    try:
        stat, p, *_ = adfuller(x, autolag='AIC')
        print(f'  ADF {label:<24} stat={stat:+.3f}  p={p:.4f}  '
              f'{"NON-STATIONARY" if p>0.05 else "stationary"}')
    except Exception as e:
        print(f'  ADF {label}: error {e}')

print('\n=== STATIONARITY (ADF, p>0.05 = non-stationary, need differencing) ===')
for c in ['tfr_popmean','H_demo','drive_demo','A_mean','patents_per_million']:
    adf(df[c].values, c)

# First difference all
print('\n=== STATIONARITY of first differences ===')
for c in ['tfr_popmean','H_demo','drive_demo','A_mean','patents_per_million']:
    adf(df[c].diff().values, f'd_{c}')

# ============================================================
# Build differenced series, drop NaN rows
# ============================================================
df['d_tfr']     = df['tfr_popmean'].diff()
df['d_Hdemo']   = df['H_demo'].diff()
df['d_Ddemo']   = df['drive_demo'].diff()
df['d_A']       = df['A_mean'].diff()
df['d_lnpat']   = np.log(df['patents_per_million']).diff()

# ============================================================
# Granger tests pairwise
# ============================================================
def granger(df_in, cause, effect, max_lag=6):
    """Test if `cause` Granger-causes `effect` (i.e. past cause helps predict effect)."""
    pair = df_in[[effect, cause]].dropna()
    if len(pair) < 25:
        return None
    try:
        res = grangercausalitytests(pair, maxlag=max_lag, verbose=False)
        # F-test p-value at each lag
        rows = []
        for lag in range(1, max_lag+1):
            if lag in res:
                f_p = res[lag][0]['ssr_ftest'][1]
                f_stat = res[lag][0]['ssr_ftest'][0]
                rows.append({'cause':cause,'effect':effect,'lag':lag,
                             'F':f_stat,'p':f_p,'n':len(pair)})
        return rows
    except Exception as e:
        print(f'  granger {cause}->{effect}: {e}')
        return None

print('\n=== GRANGER F-TESTS (differenced series, H0: cause does NOT predict effect) ===')
pairs_to_test = [
    # The main hypothesis: TFR / H_demo / D_demo cause A
    ('d_tfr',   'd_A'),
    ('d_Hdemo', 'd_A'),
    ('d_Ddemo', 'd_A'),
    # Reverse direction: A causes TFR?
    ('d_A', 'd_tfr'),
    ('d_A', 'd_Hdemo'),
    # Technology in the chain
    ('d_lnpat', 'd_tfr'),
    ('d_lnpat', 'd_A'),
    ('d_tfr',   'd_lnpat'),
]
all_rows = []
for cause, effect in pairs_to_test:
    rows = granger(df, cause, effect, max_lag=6)
    if rows:
        all_rows.extend(rows)
        # Print best-lag summary
        best = min(rows, key=lambda r: r['p'])
        sig = '***' if best['p']<0.001 else '**' if best['p']<0.01 else '*' if best['p']<0.05 else ''
        print(f'  {cause:>10} -> {effect:<10}  best at lag {best["lag"]}: '
              f'F={best["F"]:.3f}  p={best["p"]:.4f} {sig}  n={best["n"]}')
df_g = pd.DataFrame(all_rows)
df_g.to_csv(OUT / 'wave7d_granger.csv', index=False)

# Full table per pair, all lags
print('\n=== FULL GRANGER TABLE (by lag) ===')
for (cause, effect), grp in df_g.groupby(['cause','effect']):
    print(f'\n  {cause} -> {effect}:')
    for r in grp.itertuples():
        sig = '***' if r.p<0.001 else '**' if r.p<0.01 else '*' if r.p<0.05 else ''
        print(f'    lag {r.lag}: F={r.F:6.3f}  p={r.p:.4f} {sig}')

# ============================================================
# VAR (Vector Autoregression) — optional triangulation
# ============================================================
print('\n=== VAR(2) on (d_lnpat, d_tfr, d_A) — Granger from VAR ===', flush=True)
try:
    var_df = df[['d_lnpat','d_tfr','d_A']].dropna()
    if len(var_df) >= 25:
        model = VAR(var_df)
        # Lag selection
        sel = model.select_order(maxlags=6)
        print(f'  AIC-optimal lag: {sel.aic}  BIC-optimal lag: {sel.bic}')
        for p in [1, 2, 3]:
            try:
                fitted = model.fit(p)
                # Granger from VAR uses Wald test
                for cause in ['d_lnpat','d_tfr']:
                    for effect in ['d_tfr','d_A']:
                        if cause == effect: continue
                        try:
                            res = fitted.test_causality(effect, [cause], kind='f')
                            print(f'  VAR({p}): {cause} -> {effect}  F={res.test_statistic:.3f}  p={res.pvalue:.4f}')
                        except Exception:
                            pass
            except Exception as e:
                pass
except Exception as e:
    print(f'  VAR failed: {e}')

print('\n[done]', flush=True)
