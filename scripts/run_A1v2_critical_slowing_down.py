"""Critical-slowing-down (CSD) test — follow-up for A.1 v2 (draft-03-sk.md).

Scheffer et al. (2009) predict that systems approaching a bifurcation show:
  - rising variance of the state variable
  - rising lag-1 autocorrelation (AR1)
  - rising skewness (depending on bifurcation type)

For each window [ref-10, ref-1] of 17 collapse cases + 60 control windows,
compute:
  std_A, ar1_A, skew_A, std_drive, ar1_drive
and test (MWU + OLS) whether collapse cohort exceeds control,
conditional on A_start.

Outputs:
  output/A1v2_csd_window.csv
  output/A1v2_csd_tests.csv
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, skew

try:
    import statsmodels.formula.api as smf
    HAS_SM = True
except ImportError:
    HAS_SM = False

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / 'data' / 'processed'
OUT = ROOT / 'output'

COLLAPSE = [
    ('EGY_2011','EGY',2011), ('TUN_2011','TUN',2010), ('LBN_2019','LBN',2019),
    ('UKR_2014','UKR',2014), ('VEN_2014','VEN',2014), ('RUS_2014','RUS',2014),
    ('IRQ_2003','IRQ',2003), ('LBY_2011','LBY',2011), ('SYR_2011','SYR',2011),
    ('YEM_2014','YEM',2014), ('THA_2014','THA',2014), ('TUR_2016','TUR',2016),
    ('MEX_1994','MEX',1994), ('THA_1997','THA',1997), ('IDN_1998','IDN',1998),
    ('KOR_1997','KOR',1997), ('ARG_2001','ARG',2001),
]
CONTROL_ISO = ['USA','GBR','DEU','JPN','AUS','SAU','MYS','IDN','BRA','MEX','ZAF','IND']
CONTROL_YEARS = [2005, 2007, 2013, 2017, 2018]


def ar1(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 4:
        return np.nan
    x0, x1 = x[:-1], x[1:]
    x0 -= x0.mean(); x1 -= x1.mean()
    denom = np.sqrt((x0 ** 2).sum() * (x1 ** 2).sum())
    return float((x0 * x1).sum() / denom) if denom > 0 else np.nan


def safe_skew(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    return float(skew(x)) if len(x) >= 3 else np.nan


def safe_std(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    return float(np.std(x, ddof=1)) if len(x) >= 2 else np.nan


def window_csd(df, iso, ref_year, lag=10):
    mask = (df['iso3'] == iso) & (df['year'].between(ref_year - lag, ref_year - 1))
    sub = df.loc[mask].sort_values('year')
    A = sub['A'].dropna().values
    D = sub['drive'].dropna().values
    if len(A) < 3:
        return None
    return {
        'iso3': iso, 'ref_year': ref_year,
        'n_A': int(len(A)), 'n_D': int(len(D)),
        'A_start': float(A[0]), 'A_end': float(A[-1]),
        'std_A': safe_std(A), 'ar1_A': ar1(A), 'skew_A': safe_skew(A),
        'std_D': safe_std(D), 'ar1_D': ar1(D),
    }


def main():
    src = PROC / 'state_panel_debt.csv'
    df = pd.read_csv(src)
    df['drive'] = df['eps'] * (1 - df['H']) - df['kappa'] * (1 - df['gamma'])

    rows = []
    for label, iso, ref in COLLAPSE:
        r = window_csd(df, iso, ref)
        if r: rows.append({**r, 'label': label, 'is_collapse': 1})
    for iso in CONTROL_ISO:
        for yr in CONTROL_YEARS:
            r = window_csd(df, iso, yr)
            if r: rows.append({**r, 'label': f'{iso}_{yr}', 'is_collapse': 0})

    w = pd.DataFrame(rows)
    w.to_csv(OUT / 'A1v2_csd_window.csv', index=False)
    print(f'windows: {len(w)} (pos={int(w.is_collapse.sum())} '
          f'neg={int((1-w.is_collapse).sum())})')

    pos = w[w.is_collapse == 1]; neg = w[w.is_collapse == 0]
    tests = []

    def mwu(metric, alt='two-sided'):
        a = pos[metric].dropna(); b = neg[metric].dropna()
        if len(a) < 3 or len(b) < 3:
            return dict(test=f'MWU_{alt}', metric=metric, n_pos=len(a),
                        n_neg=len(b), stat=np.nan, p=np.nan,
                        mean_pos=np.nan, mean_neg=np.nan)
        u, p = mannwhitneyu(a, b, alternative=alt)
        return dict(test=f'MWU_{alt}', metric=metric,
                    n_pos=len(a), n_neg=len(b),
                    stat=float(u), p=float(p),
                    mean_pos=float(a.mean()), mean_neg=float(b.mean()))

    for m in ['std_A', 'ar1_A', 'skew_A', 'std_D', 'ar1_D']:
        # one-sided greater (CSD predicts collapse > control)
        tests.append(mwu(m, 'greater'))
        tests.append(mwu(m, 'two-sided'))

    # OLS controlling for A_start
    if HAS_SM:
        for metric in ['std_A', 'ar1_A', 'std_D']:
            reg = w.dropna(subset=[metric, 'A_start']).copy()
            if len(reg) < 10:
                continue
            m = smf.ols(f'{metric} ~ is_collapse + A_start',
                        data=reg).fit(cov_type='cluster',
                                      cov_kwds={'groups': reg['iso3']})
            print(f'\n=== OLS {metric} ~ is_collapse + A_start  '
                  f'(n={len(reg)}, R²={m.rsquared:.3f}) ===')
            print(m.summary().tables[1])
            for name in ['Intercept', 'is_collapse', 'A_start']:
                tests.append(dict(
                    test=f'OLS_{metric}', metric=name,
                    n_pos=int(reg.is_collapse.sum()),
                    n_neg=int((1 - reg.is_collapse).sum()),
                    stat=float(m.params[name]),
                    p=float(m.pvalues[name]),
                    mean_pos=float(m.bse[name]),
                    mean_neg=float(m.rsquared),
                ))

    t = pd.DataFrame(tests)
    t.to_csv(OUT / 'A1v2_csd_tests.csv', index=False)
    print('\n=== MWU summary (collapse vs control) ===')
    print(t[t.test.str.startswith('MWU_two')].to_string(
        index=False, float_format=lambda x: f'{x:.4f}'))


if __name__ == '__main__':
    main()
