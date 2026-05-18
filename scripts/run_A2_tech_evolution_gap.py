"""Test for Dodatok A.2 (draft-03-sk.md).

Claim: A grows because v_T (technology speed) outpaces v_E
(evolution/human-capital speed). Falsifiable proxy:
   v_T = Δ log(patents per capita)
   v_E = Δ secondary-school enrolment rate
   gap = z(v_T) − z(v_E)
   ΔA(5y or 10y) ~ gap + A_start + country FE

If A.2 holds, gap should have a positive and significant coefficient
on ΔA.

Outputs:
  data/raw/IP.PAT.RESD.json          (resident patent applications)
  data/raw/SE.SEC.ENRR.json          (secondary enrolment, gross %)
  data/raw/SP.POP.TOTL.json          (population, total)
  output/A2_tech_evol_panel.csv      (merged country-year features)
  output/A2_tech_evol_tests.csv      (regression coefficients per horizon)
"""
import json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import requests

try:
    import statsmodels.formula.api as smf
    HAS_SM = True
except ImportError:
    HAS_SM = False

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / 'data' / 'raw'
PROC = ROOT / 'data' / 'processed'
OUT = ROOT / 'output'

WB = 'https://api.worldbank.org/v2/country/all/indicator/{code}?format=json&per_page=20000&date=1960:2023'
INDICATORS = {
    'IP.PAT.RESD': 'patents_res',     # resident patent applications
    'SE.SEC.ENRR': 'sec_enrol',       # secondary enrolment, gross %
    'SP.POP.TOTL': 'pop',             # population, total
}


def fetch(code):
    fp = RAW / f'{code}.json'
    if fp.exists() and fp.stat().st_size > 1000:
        return fp
    r = requests.get(WB.format(code=code), timeout=60)
    r.raise_for_status()
    fp.write_bytes(r.content)
    print(f'fetched {code} -> {fp.stat().st_size} B')
    return fp


def load_wb(code):
    fp = fetch(code)
    data = json.loads(fp.read_text())
    if not isinstance(data, list) or len(data) < 2 or data[1] is None:
        return pd.DataFrame()
    rows = []
    for r in data[1]:
        v = r.get('value')
        if v is None:
            continue
        rows.append({
            'iso3': r['countryiso3code'],
            'year': int(r['date']),
            'value': float(v),
        })
    return pd.DataFrame(rows)


def main():
    # 1. fetch + load
    panels = {}
    for code, name in INDICATORS.items():
        df = load_wb(code).rename(columns={'value': name})
        panels[name] = df
        print(f'{name}: {len(df)} rows')

    # 2. merge
    merged = panels['patents_res'].merge(panels['pop'], on=['iso3', 'year'], how='outer')\
                                  .merge(panels['sec_enrol'], on=['iso3', 'year'], how='outer')
    merged['patents_per_capita'] = merged['patents_res'] / merged['pop']
    # log patents per million (avoid log0)
    merged['log_pat_pm'] = np.log10(merged['patents_per_capita'] * 1e6 + 0.1)

    # 3. merge with state_panel_wid for A_wid
    state = pd.read_csv(PROC / 'state_panel_wid.csv')[['iso3', 'year', 'A_wid', 'A_gini']]
    panel = state.merge(merged[['iso3','year','log_pat_pm','sec_enrol']],
                        on=['iso3','year'], how='inner').sort_values(['iso3','year'])

    # 4. compute horizon deltas (5y, 10y)
    out_rows = []
    for horizon in [5, 10]:
        for iso, g in panel.groupby('iso3'):
            g = g.set_index('year').sort_index()
            # iterate over years where both endpoints exist
            for y0 in g.index:
                y1 = y0 + horizon
                if y1 not in g.index:
                    continue
                row0, row1 = g.loc[y0], g.loc[y1]
                # require A_wid endpoints + log_pat_pm + sec_enrol endpoints
                if any(pd.isna(row0.get(k)) or pd.isna(row1.get(k))
                       for k in ['A_wid','log_pat_pm','sec_enrol']):
                    continue
                out_rows.append({
                    'iso3': iso, 'horizon': horizon, 'year_start': y0, 'year_end': y1,
                    'A_start': row0['A_wid'],
                    'dA': row1['A_wid'] - row0['A_wid'],
                    'v_T': row1['log_pat_pm'] - row0['log_pat_pm'],
                    'v_E': (row1['sec_enrol'] - row0['sec_enrol']) / 100.0,
                })
    feats = pd.DataFrame(out_rows)
    # z-standardize within horizon to build gap
    feats['gap'] = np.nan
    for h, sub in feats.groupby('horizon'):
        zT = (sub['v_T'] - sub['v_T'].mean()) / sub['v_T'].std()
        zE = (sub['v_E'] - sub['v_E'].mean()) / sub['v_E'].std()
        feats.loc[sub.index, 'gap'] = zT - zE
    feats.to_csv(OUT / 'A2_tech_evol_panel.csv', index=False)
    print(f'\npanel rows: {len(feats)}  '
          f'(5y={int((feats.horizon==5).sum())}, 10y={int((feats.horizon==10).sum())})')

    # 5. regressions per horizon
    test_rows = []
    if HAS_SM:
        for h in [5, 10]:
            sub = feats[feats.horizon == h].dropna(subset=['dA','gap','A_start'])
            if len(sub) < 20:
                continue
            m = smf.ols('dA ~ gap + A_start', data=sub).fit(
                cov_type='cluster', cov_kwds={'groups': sub['iso3']})
            print(f'\n=== Δ{h}y OLS dA ~ gap + A_start  '
                  f'(n={len(sub)}, R²={m.rsquared:.3f}) ===')
            print(m.summary().tables[1])
            for name in ['Intercept','gap','A_start']:
                test_rows.append({
                    'horizon': h, 'spec': 'gap+A_start',
                    'param': name, 'coef': m.params[name], 'se': m.bse[name],
                    'p': m.pvalues[name], 'n': len(sub), 'R2': m.rsquared,
                })
            # also bare v_T and v_E (without z-gap) for component-level check
            m2 = smf.ols('dA ~ v_T + v_E + A_start', data=sub).fit(
                cov_type='cluster', cov_kwds={'groups': sub['iso3']})
            print(m2.summary().tables[1])
            for name in ['Intercept','v_T','v_E','A_start']:
                test_rows.append({
                    'horizon': h, 'spec': 'v_T+v_E+A_start',
                    'param': name, 'coef': m2.params[name], 'se': m2.bse[name],
                    'p': m2.pvalues[name], 'n': len(sub), 'R2': m2.rsquared,
                })
    pd.DataFrame(test_rows).to_csv(OUT / 'A2_tech_evol_tests.csv', index=False)
    print(f'\nsaved → output/A2_tech_evol_panel.csv, A2_tech_evol_tests.csv')


if __name__ == '__main__':
    main()
