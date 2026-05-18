"""Wave 5b — robustified global contagion (replaces Wave 5).

Opravy numerickej nestability v Wave 5:
  1. null_center  = median(null_deltas) namiesto mean
  2. null_scale   = 1.4826 * MAD(null_deltas) namiesto std (robust to outliers)
  3. Floor null_scale at SCALE_FLOOR (= 0.005) — eliminuje division-by-near-zero
  4. Vyžadujeme n_null_valid ≥ 4 (Wave 5 malo 3)
  5. z_p = clip((d_p - null_center)/null_scale, -Z_CLIP, +Z_CLIP), Z_CLIP=5
  6. Inferential test: Wilcoxon signed-rank (median-based, robust)
     namiesto t-testu

Indikátory: ako Wave 5.

Výstup:
  - output/wave5b_all_responses.csv
  - output/wave5b_top_responders.csv
  - output/wave5b_country_rezonance.csv
  - output/wave5b_region_test.csv
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
RAW  = ROOT / 'data' / 'raw'
PROC = ROOT / 'data' / 'processed'
OUT  = ROOT / 'output'

CASES = [
    ('EGY_2011','EGY',2011,'arab_spring'),
    ('TUN_2011','TUN',2010,'arab_spring'),
    ('LBN_2019','LBN',2019,'debt_crisis'),
    ('UKR_2014','UKR',2014,'regime_change'),
    ('VEN_2014','VEN',2014,'authoritarian_drift'),
    ('RUS_2014','RUS',2014,'authoritarian_drift'),
    ('IRQ_2003','IRQ',2003,'foreign_intervention'),
    ('LBY_2011','LBY',2011,'arab_spring'),
    ('SYR_2011','SYR',2011,'arab_spring'),
    ('YEM_2014','YEM',2014,'civil_war'),
    ('THA_2014','THA',2014,'coup'),
    ('TUR_2016','TUR',2016,'coup'),
    ('MEX_1994','MEX',1994,'currency_crisis'),
    ('THA_1997','THA',1997,'currency_crisis'),
    ('IDN_1998','IDN',1998,'currency_crisis'),
    ('KOR_1997','KOR',1997,'currency_crisis'),
    ('ARG_2001','ARG',2001,'debt_crisis'),
    ('EGY_2013','EGY',2013,'coup'),
    ('SDN_2019','SDN',2019,'revolution'),
    ('MMR_2021','MMR',2021,'coup'),
    ('ZWE_2008','ZWE',2008,'hyperinflation'),
    ('AFG_2021','AFG',2021,'foreign_intervention'),
    ('USSR_1991','RUS',1991,'regime_failure'),
    ('YUG_1991_HRV','HRV',1991,'separation'),
    ('YUG_1991_SVN','SVN',1991,'separation'),
    ('CSK_1993_CZE','CZE',1993,'separation'),
    ('CSK_1993_SVK','SVK',1993,'separation'),
    ('IRN_1979','IRN',1979,'revolution'),
    ('SDN_1989','SDN',1989,'coup'),
]
HT_NAMES = {1:'EastEur',2:'LatAm',3:'MENA',4:'SSA',5:'WestEurNAm',
            6:'EAsia',7:'SEAsia',8:'SAsia',9:'Pacific',10:'Caribbean'}

PRE_WIN = (-3, -1); POST_WIN = (0, 2)
COLLAPSE_BUFFER = 5
NULL_N_REFS = 8                 # ↑ from 5
NULL_N_REQUIRED = 4
NULL_RANGE = (1965, 2018)
SCALE_FLOOR = 0.005
Z_CLIP = 5.0
INDICATORS = ['A','eps','H','kappa','gamma_filled','drive_filled']

panel = pd.read_csv(PROC / 'state_panel_debt.csv')
qog = pd.read_csv(RAW / 'qog' / 'qog_bas_ts.csv',
                  usecols=['ccodealp','year','vdem_corr','ht_region'],
                  low_memory=False).rename(columns={'ccodealp':'iso3'})
panel = panel.merge(qog, on=['iso3','year'], how='left')
panel['gamma_filled'] = panel['gamma'].fillna(panel['vdem_corr'])
panel['drive_filled'] = panel['eps']*(1-panel['H']) - panel['kappa']*(1-panel['gamma_filled'])

region_map = (panel.dropna(subset=['ht_region'])
              .groupby('iso3')['ht_region']
              .agg(lambda s: s.mode().iloc[0]).to_dict())
collapse_years_by_iso = {}
for _, iso, yr, _t in CASES:
    collapse_years_by_iso.setdefault(iso, []).append(yr)

ALL_ISOS = sorted(panel.iso3.unique().tolist())

def window_mean(iso3, y_from, y_to):
    sub = panel[(panel.iso3 == iso3) & panel.year.between(y_from, y_to)]
    if sub.empty:
        return {c: np.nan for c in INDICATORS}, 0
    return {c: sub[c].mean() for c in INDICATORS}, len(sub)

def delta(iso3, ref_year):
    pre, n1 = window_mean(iso3, ref_year + PRE_WIN[0], ref_year + PRE_WIN[1])
    post, n2 = window_mean(iso3, ref_year + POST_WIN[0], ref_year + POST_WIN[1])
    return {c: post[c] - pre[c] for c in INDICATORS}, n1, n2

def robust_z(d_p, null_list, clip=Z_CLIP, floor=SCALE_FLOOR):
    arr = np.array([d for d in null_list if pd.notna(d)])
    if len(arr) < NULL_N_REQUIRED:
        return np.nan, np.nan, np.nan
    med = np.median(arr)
    mad = np.median(np.abs(arr - med))
    scale = max(1.4826 * mad, floor)
    if pd.isna(d_p):
        return np.nan, med, scale
    z = (d_p - med) / scale
    return float(np.clip(z, -clip, clip)), med, scale

rng = np.random.default_rng(7)
rows = []
for label, c_iso, c_year, ctype in CASES:
    c_region = region_map.get(c_iso, np.nan)
    for p in ALL_ISOS:
        if p == c_iso:
            continue
        if any(abs(c_year - y) <= COLLAPSE_BUFFER
               for y in collapse_years_by_iso.get(p, [])):
            continue
        d_p, n1, n2 = delta(p, c_year)
        if n1 < 2 or n2 < 2:
            continue
        forbidden = set(range(c_year-COLLAPSE_BUFFER, c_year+COLLAPSE_BUFFER+1))
        for y in collapse_years_by_iso.get(p, []):
            forbidden.update(range(y-COLLAPSE_BUFFER, y+COLLAPSE_BUFFER+1))
        valid = [y for y in range(NULL_RANGE[0], NULL_RANGE[1]+1)
                 if y not in forbidden]
        if len(valid) < NULL_N_REFS:
            continue
        refs = rng.choice(valid, NULL_N_REFS, replace=False)
        null_per_ind = {c: [] for c in INDICATORS}
        for ry in refs:
            d_n, np1, np2 = delta(p, int(ry))
            if np1 >= 2 and np2 >= 2:
                for c in INDICATORS:
                    null_per_ind[c].append(d_n[c])

        p_region = region_map.get(p, np.nan)
        same_region = (int(p_region == c_region)
                       if not pd.isna(p_region) and not pd.isna(c_region)
                       else np.nan)
        row = {'case':label,'collapse_iso':c_iso,'collapse_year':c_year,
               'collapse_type':ctype,'peer':p,
               'peer_region':HT_NAMES.get(int(p_region),'?') if not pd.isna(p_region) else '?',
               'same_region':same_region}
        valid_ok = True
        for c in INDICATORS:
            z, med, scale = robust_z(d_p[c], null_per_ind[c])
            row[f'd_{c}']     = d_p[c]
            row[f'null_med_{c}'] = med
            row[f'null_scale_{c}'] = scale
            row[f'z_{c}']     = z
        rows.append(row)

df = pd.DataFrame(rows)
df.to_csv(OUT / 'wave5b_all_responses.csv', index=False)
print(f'rows: {len(df)}, cases: {df.case.nunique()}/{len(CASES)}', flush=True)

# Sanity check: z-distribution
print('\n=== z_drive_filled distribution (robust) ===')
v = df['z_drive_filled'].dropna()
print(f'  n={len(v)}  mean={v.mean():.3f}  median={v.median():.3f}  '
      f'std={v.std():.3f}  q05={v.quantile(0.05):.2f}  q95={v.quantile(0.95):.2f}')
print(f'  saturated at clip (|z|=5): {(v.abs() >= 4.99).sum()} obs ({100*(v.abs() >= 4.99).mean():.1f}%)')

# ============================================================
# Same-region vs non-region: Wilcoxon (robust)
# ============================================================
print('\n=== SAME-REGION vs NON-REGION (robust, Wilcoxon signed-rank vs 0) ===',
      flush=True)
test_rows = []
for c in ['drive_filled','gamma_filled','A','eps','H','kappa']:
    for name, mask in [('same', df.same_region == 1), ('nonregion', df.same_region == 0)]:
        v = df.loc[mask, f'z_{c}'].dropna()
        if len(v) < 20: continue
        try:
            t_stat, p = stats.wilcoxon(v, alternative='two-sided',
                                       zero_method='wilcox')
        except Exception:
            t_stat, p = np.nan, np.nan
        test_rows.append({'indicator':c,'group':name,'n':len(v),
                          'median':float(v.median()),'mean':float(v.mean()),
                          'wilcoxon_p':p})
df_test = pd.DataFrame(test_rows)
print(df_test.to_string(index=False, float_format=lambda x: f'{x:8.4f}'))
df_test.to_csv(OUT / 'wave5b_region_test.csv', index=False)

# Direct comparison: same vs non-region Mann-Whitney
print('\n=== SAME vs NON-REGION (Mann-Whitney U, per indicator) ===')
mw_rows = []
for c in ['drive_filled','gamma_filled','A']:
    s = df.loc[df.same_region == 1, f'z_{c}'].dropna()
    n = df.loc[df.same_region == 0, f'z_{c}'].dropna()
    if len(s) < 10 or len(n) < 10: continue
    u, p = stats.mannwhitneyu(s, n, alternative='two-sided')
    mw_rows.append({'indicator':c,'n_same':len(s),'n_non':len(n),
                    'median_same':float(s.median()),'median_non':float(n.median()),
                    'mean_same':float(s.mean()),'mean_non':float(n.mean()),
                    'U':u,'p':p})
print(pd.DataFrame(mw_rows).to_string(index=False, float_format=lambda x: f'{x:8.4f}'))

# ============================================================
# Top responders per case (after robustification)
# ============================================================
print('\n=== TOP 5 +/- responders per case (robust z_drive, after clipping) ===',
      flush=True)
top_rows = []
for case, sub in df.groupby('case'):
    sub_v = sub.dropna(subset=['z_drive_filled']).copy()
    if sub_v.empty: continue
    top_pos = sub_v.nlargest(5, 'z_drive_filled')
    top_neg = sub_v.nsmallest(5, 'z_drive_filled')
    for direction, dd in [('pos',top_pos),('neg',top_neg)]:
        for r in dd.itertuples():
            top_rows.append({'case':case,'direction':direction,
                             'peer':r.peer,'peer_region':r.peer_region,
                             'same_region':r.same_region,
                             'z_drive':r.z_drive_filled,'z_A':r.z_A,
                             'z_gamma':r.z_gamma_filled})
df_top = pd.DataFrame(top_rows)
df_top.to_csv(OUT / 'wave5b_top_responders.csv', index=False)

SELECT = ['THA_1997','TUN_2011','EGY_2013','USSR_1991','SDN_2019','LBN_2019',
          'AFG_2021','VEN_2014']
for case in SELECT:
    sub = df_top[df_top.case == case]
    if sub.empty: continue
    print(f'\n  --- {case} ---')
    print(sub[['direction','peer','peer_region','same_region','z_drive','z_A','z_gamma']]
          .to_string(index=False, float_format=lambda x: f'{x:6.2f}'))

# ============================================================
# Country rezonance (robust)
# ============================================================
print('\n=== TOP 20 CRISIS-REZONANT (mean |z_drive|, n_cases ≥ 20) ===',
      flush=True)
rez = df.dropna(subset=['z_drive_filled']).copy()
rez['abs_z'] = rez['z_drive_filled'].abs()
g = (rez.groupby('peer')
        .agg(n_cases=('case','count'),
             mean_abs_z=('abs_z','mean'),
             median_abs_z=('abs_z','median'),
             mean_z=('z_drive_filled','mean'),
             median_z=('z_drive_filled','median'))
        .reset_index())
g = g[g.n_cases >= 20]
g = g.sort_values('median_abs_z', ascending=False)
g.to_csv(OUT / 'wave5b_country_rezonance.csv', index=False)
print(g.head(20).to_string(index=False, float_format=lambda x: f'{x:7.3f}'))

print('\n[done]', flush=True)
