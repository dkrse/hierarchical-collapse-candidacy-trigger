"""Test for Dodatok A.1 (draft-03-sk.md).

Claim: pre-collapse cohort has significantly positive cumulative drive
∫ D dt over [ref-10, ref-1] window compared to stable controls *conditional
on the starting A(t=−10y)*.

Method:
1. Load state_panel with (A, ε, H, κ, γ); compute D = ε(1−H) − κ(1−γ).
2. For each of 17 collapse cases and 60 control windows
   (12 countries × 5 stable years), aggregate over [ref-10, ref-1]:
     - sum_D: simple sum of available annual drive values
     - mean_D: sum/n_obs (handles ragged coverage)
     - A_start = A at first available year ≥ ref-10
     - A_end   = A at last available year ≤ ref-1
     - dA      = A_end − A_start
     - n_obs   = number of years with non-NaN D
3. Tests:
   (a) Mann–Whitney sum_D and dA between cohorts (raw).
   (b) OLS dA ~ mean_D + A_start + is_collapse, cluster-robust by iso3.
       Coefficient on `mean_D` ≠ 0 conditional on starting A is the
       direct A.1 test.
   (c) Within-cohort Pearson correlation r(sum_D, dA).
4. Save:
     output/A1_cumulative_drive_window.csv  (per-window aggregates)
     output/A1_cumulative_drive_tests.csv   (summary table)
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, pearsonr

try:
    import statsmodels.formula.api as smf
    HAS_SM = True
except ImportError:
    HAS_SM = False

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / 'data' / 'processed'
OUT = ROOT / 'output'

# 17 collapse cases from Wave 1 (iso3 + ref_year)
COLLAPSE = [
    ('EGY_2011','EGY',2011), ('TUN_2011','TUN',2010), ('LBN_2019','LBN',2019),
    ('UKR_2014','UKR',2014), ('VEN_2014','VEN',2014), ('RUS_2014','RUS',2014),
    ('IRQ_2003','IRQ',2003), ('LBY_2011','LBY',2011), ('SYR_2011','SYR',2011),
    ('YEM_2014','YEM',2014), ('THA_2014','THA',2014), ('TUR_2016','TUR',2016),
    ('MEX_1994','MEX',1994), ('THA_1997','THA',1997), ('IDN_1998','IDN',1998),
    ('KOR_1997','KOR',1997), ('ARG_2001','ARG',2001),
]
# 12 control countries × 5 stable ref years
CONTROL_ISO = ['USA','GBR','DEU','JPN','AUS','SAU','MYS','IDN','BRA','MEX','ZAF','IND']
CONTROL_YEARS = [2005, 2007, 2013, 2017, 2018]


def load_panel():
    fp_debt = PROC / 'state_panel_debt.csv'
    fp_base = PROC / 'state_panel.csv'
    df = pd.read_csv(fp_debt if fp_debt.exists() else fp_base)
    needed = ['iso3', 'year', 'A', 'eps', 'H', 'kappa', 'gamma']
    df = df[[c for c in needed if c in df.columns]].copy()
    df['drive'] = df['eps'] * (1 - df['H']) - df['kappa'] * (1 - df['gamma'])
    return df


def window_stats(df, iso, ref_year, lag=10):
    mask = (df['iso3'] == iso) & (df['year'].between(ref_year - lag, ref_year - 1))
    sub = df.loc[mask].sort_values('year')
    if sub.empty:
        return None
    sub_d = sub.dropna(subset=['drive'])
    sub_a = sub.dropna(subset=['A'])
    if sub_a.empty:
        return None
    return {
        'iso3': iso,
        'ref_year': ref_year,
        'n_obs_drive': int(len(sub_d)),
        'n_obs_A': int(len(sub_a)),
        'sum_D': float(sub_d['drive'].sum()) if len(sub_d) else np.nan,
        'mean_D': float(sub_d['drive'].mean()) if len(sub_d) else np.nan,
        'A_start': float(sub_a['A'].iloc[0]),
        'A_end': float(sub_a['A'].iloc[-1]),
        'dA': float(sub_a['A'].iloc[-1] - sub_a['A'].iloc[0]),
        'year_first': int(sub_a['year'].iloc[0]),
        'year_last': int(sub_a['year'].iloc[-1]),
    }


def main():
    df = load_panel()
    rows = []
    for label, iso, ref in COLLAPSE:
        r = window_stats(df, iso, ref)
        if r:
            r.update({'label': label, 'is_collapse': 1})
            rows.append(r)
    for iso in CONTROL_ISO:
        for yr in CONTROL_YEARS:
            r = window_stats(df, iso, yr)
            if r:
                r.update({'label': f'{iso}_{yr}', 'is_collapse': 0})
                rows.append(r)
    w = pd.DataFrame(rows)
    w.to_csv(OUT / 'A1_cumulative_drive_window.csv', index=False)
    print(f'windows: {len(w)}  (pos={int(w.is_collapse.sum())} '
          f'neg={int((1-w.is_collapse).sum())})')

    # Coverage filter: need >=3 years of drive obs
    w_ok = w[w['n_obs_drive'] >= 3].copy()
    print(f'with >=3 drive obs: {len(w_ok)}  '
          f'(pos={int(w_ok.is_collapse.sum())} '
          f'neg={int((1-w_ok.is_collapse).sum())})')

    pos = w_ok[w_ok.is_collapse == 1]
    neg = w_ok[w_ok.is_collapse == 0]
    tests = []

    def mwu(metric):
        a = pos[metric].dropna(); b = neg[metric].dropna()
        if len(a) < 3 or len(b) < 3:
            return dict(test='MWU', metric=metric, n_pos=len(a), n_neg=len(b),
                        stat=np.nan, p=np.nan, mean_pos=np.nan, mean_neg=np.nan)
        u, p = mannwhitneyu(a, b, alternative='two-sided')
        return dict(test='MWU', metric=metric, n_pos=len(a), n_neg=len(b),
                    stat=float(u), p=float(p),
                    mean_pos=float(a.mean()), mean_neg=float(b.mean()))

    for m in ['sum_D', 'mean_D', 'dA', 'A_start', 'A_end']:
        tests.append(mwu(m))

    # OLS dA ~ mean_D + A_start + is_collapse
    reg_w = w_ok.dropna(subset=['dA', 'mean_D', 'A_start']).copy()
    if HAS_SM and len(reg_w) >= 10:
        m = smf.ols('dA ~ mean_D + A_start + is_collapse', data=reg_w).fit(
            cov_type='cluster', cov_kwds={'groups': reg_w['iso3']})
        for name in ['Intercept', 'mean_D', 'A_start', 'is_collapse']:
            tests.append(dict(
                test='OLS', metric=name,
                n_pos=int(reg_w.is_collapse.sum()),
                n_neg=int((1 - reg_w.is_collapse).sum()),
                stat=float(m.params[name]),
                p=float(m.pvalues[name]),
                mean_pos=float(m.bse[name]),  # std err in mean_pos slot
                mean_neg=float(m.rsquared),   # R² piggybacked in mean_neg
            ))
        print(f'\nOLS dA ~ mean_D + A_start + is_collapse  '
              f'(n={len(reg_w)}, R²={m.rsquared:.3f})')
        print(m.summary().tables[1])

    # Cohort correlations sum_D vs dA
    for label, sub in [('all', w_ok), ('collapse', pos), ('control', neg)]:
        s = sub.dropna(subset=['sum_D', 'dA'])
        if len(s) < 3:
            continue
        r, p = pearsonr(s['sum_D'], s['dA'])
        tests.append(dict(test=f'Pearson_{label}', metric='sum_D~dA',
                          n_pos=len(s), n_neg=0, stat=float(r), p=float(p),
                          mean_pos=np.nan, mean_neg=np.nan))

    t = pd.DataFrame(tests)
    t.to_csv(OUT / 'A1_cumulative_drive_tests.csv', index=False)
    print('\n=== Test results ===')
    print(t.to_string(index=False, float_format=lambda x: f'{x:.4f}'))


if __name__ == '__main__':
    main()
