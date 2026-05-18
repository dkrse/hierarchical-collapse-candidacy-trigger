"""Wave 5 — globálna contagion analýza (bez regionálneho obmedzenia).

Otázka: ktoré krajiny v paneli (nie len regionálni susedia) najsilnejšie
reagujú v after-only okne po kolapse v c? Hľadáme **netriviálne prepojenia**
mimo geografie — koloniálne, ideologické, finančné, jazykové.

Metóda:
  - pre každý collapse case (c, t_c):
    * pre KAŽDÚ inú krajinu p (≠ c, nie v ±5y collapse buffer):
      Δ_p = mean(post) - mean(pre)  v indikátoroch (A, eps, H, kappa,
            gamma_filled, drive_filled).
      null_p = 5 náhodných stable rokov pre p; null_mean, null_std.
      z_p = (Δ_p - null_mean) / null_std.
  - Per case: top-K krajín podľa |z_drive| (najsilnejšie pozitívne aj negat.).
  - Per country agg: priemer |z_drive| naprieč všetkými cases = "kto najviac
    rezonuje s globálnymi kolapsmi".
  - Diskovať: ne-regionálne top-rezonéry (mimo HT_region of c).

Výstup:
  - output/wave5_all_responses.csv   — long table (case × peer × indikátor)
  - output/wave5_top_responders.csv  — top 10 +/- z per case
  - output/wave5_country_rezonance.csv — per-peer agregát naprieč cases
"""
from pathlib import Path
import numpy as np
import pandas as pd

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

HT_NAMES = {1:'EastEur', 2:'LatAm', 3:'MENA', 4:'SSA', 5:'WestEurNAm',
            6:'EAsia', 7:'SEAsia', 8:'SAsia', 9:'Pacific', 10:'Caribbean'}

PRE_WIN = (-3, -1)
POST_WIN = (0, 2)
COLLAPSE_BUFFER = 5
NULL_N_REFS = 5
NULL_RANGE = (1965, 2018)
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
              .agg(lambda s: s.mode().iloc[0])
              .to_dict())

collapse_years_by_iso = {}
for _, iso, yr, _t in CASES:
    collapse_years_by_iso.setdefault(iso, []).append(yr)

ALL_ISOS = sorted(panel.iso3.unique().tolist())
print(f'panel countries: {len(ALL_ISOS)}', flush=True)

def window_mean(iso3, y_from, y_to):
    sub = panel[(panel.iso3 == iso3) & panel.year.between(y_from, y_to)]
    if sub.empty:
        return {c: np.nan for c in INDICATORS}, 0
    return {c: sub[c].mean() for c in INDICATORS}, len(sub)

def delta(iso3, ref_year):
    pre, n1 = window_mean(iso3, ref_year + PRE_WIN[0], ref_year + PRE_WIN[1])
    post, n2 = window_mean(iso3, ref_year + POST_WIN[0], ref_year + POST_WIN[1])
    return {c: post[c] - pre[c] for c in INDICATORS}, n1, n2

rng = np.random.default_rng(7)
rows = []
for label, c_iso, c_year, ctype in CASES:
    c_region = region_map.get(c_iso, np.nan)
    for p in ALL_ISOS:
        if p == c_iso:
            continue
        # Skip if p has collapse within ±buffer of c_year
        if any(abs(c_year - y) <= COLLAPSE_BUFFER
               for y in collapse_years_by_iso.get(p, [])):
            continue
        d_p, n1, n2 = delta(p, c_year)
        if n1 < 2 or n2 < 2:
            continue
        # Null distribution for p
        forbidden = set(range(c_year - COLLAPSE_BUFFER,
                              c_year + COLLAPSE_BUFFER + 1))
        for y in collapse_years_by_iso.get(p, []):
            forbidden.update(range(y - COLLAPSE_BUFFER, y + COLLAPSE_BUFFER + 1))
        valid = [y for y in range(NULL_RANGE[0], NULL_RANGE[1] + 1)
                 if y not in forbidden]
        if len(valid) < NULL_N_REFS:
            continue
        refs = rng.choice(valid, NULL_N_REFS, replace=False)
        null_d = []
        for ry in refs:
            d_n, np1, np2 = delta(p, int(ry))
            if np1 >= 2 and np2 >= 2:
                null_d.append(d_n)
        if len(null_d) < 3:
            continue
        p_region = region_map.get(p, np.nan)
        same_region = int(p_region == c_region) if not pd.isna(p_region) and not pd.isna(c_region) else np.nan

        row = {'case': label, 'collapse_iso': c_iso, 'collapse_year': c_year,
               'collapse_type': ctype, 'peer': p,
               'peer_region': HT_NAMES.get(int(p_region), '?') if not pd.isna(p_region) else '?',
               'same_region': same_region}
        for c in INDICATORS:
            mu_n  = np.nanmean([d[c] for d in null_d])
            std_n = np.nanstd([d[c] for d in null_d], ddof=1)
            row[f'd_{c}']      = d_p[c]
            row[f'null_mu_{c}']= mu_n
            row[f'z_{c}']      = ((d_p[c] - mu_n)/std_n
                                  if std_n and std_n > 0 else np.nan)
        rows.append(row)

df = pd.DataFrame(rows)
df.to_csv(OUT / 'wave5_all_responses.csv', index=False)
print(f'\nall-response rows: {len(df)} ({df.case.nunique()} cases × ~{int(len(df)/df.case.nunique())} peers)', flush=True)

# ============================================================
# Top responders per case (by |z_drive_filled|)
# ============================================================
print('\n=== TOP 5 +/- responders per case (by z_drive_filled) ===', flush=True)
top_rows = []
for case, sub in df.groupby('case'):
    sub_v = sub.dropna(subset=['z_drive_filled']).copy()
    if sub_v.empty:
        continue
    top_pos = sub_v.nlargest(5, 'z_drive_filled')
    top_neg = sub_v.nsmallest(5, 'z_drive_filled')
    for direction, dd in [('pos', top_pos), ('neg', top_neg)]:
        for r in dd.itertuples():
            top_rows.append({'case': case, 'direction': direction,
                             'peer': r.peer, 'peer_region': r.peer_region,
                             'same_region': r.same_region,
                             'z_drive': r.z_drive_filled,
                             'z_A': r.z_A, 'z_gamma': r.z_gamma_filled})
df_top = pd.DataFrame(top_rows)
df_top.to_csv(OUT / 'wave5_top_responders.csv', index=False)

# Pretty print: 4 selected interesting cases
SELECT = ['THA_1997','TUN_2011','EGY_2013','USSR_1991','SDN_2019','LBN_2019']
for case in SELECT:
    sub = df_top[df_top.case == case]
    if sub.empty: continue
    print(f'\n  --- {case} ---')
    print(sub[['direction','peer','peer_region','same_region','z_drive','z_A','z_gamma']]
          .to_string(index=False, float_format=lambda x: f'{x:6.2f}'))

# ============================================================
# Country "rezonance" — for each peer, mean |z_drive| across all cases
# ============================================================
print('\n=== TOP 20 CRISIS-REZONANT COUNTRIES (mean |z_drive| naprieč 29 cases) ===',
      flush=True)
rez = df.dropna(subset=['z_drive_filled']).copy()
rez['abs_z'] = rez['z_drive_filled'].abs()
g = (rez.groupby('peer')
        .agg(n_cases=('case','count'),
             mean_abs_z=('abs_z','mean'),
             mean_z=('z_drive_filled','mean'),
             mean_z_A=('z_A','mean'),
             mean_z_gamma=('z_gamma_filled','mean'))
        .reset_index())
g = g[g.n_cases >= 20]  # peer must have appeared in ≥20 cases for stable agg
g = g.sort_values('mean_abs_z', ascending=False)
g.to_csv(OUT / 'wave5_country_rezonance.csv', index=False)
print(g.head(20).to_string(index=False, float_format=lambda x: f'{x:6.3f}'))

# ============================================================
# Same-region vs non-region comparison
# ============================================================
print('\n=== SAME-REGION vs NON-REGION peer responses (pooled) ===', flush=True)
for grp_name, grp in [('SAME REGION (peer ∈ region_c)', df[df.same_region == 1]),
                      ('NON REGION (peer ∉ region_c)', df[df.same_region == 0])]:
    print(f'\n{grp_name}: n={len(grp)}')
    for c in ['drive_filled','A','gamma_filled']:
        v = grp[f'z_{c}'].dropna()
        if len(v) < 10: continue
        from scipy import stats as st
        t, p = st.ttest_1samp(v, 0)
        print(f'  z_{c}: mean={v.mean():.4f}  std={v.std():.4f}  t={t:.2f}  p={p:.4g}  n={len(v)}')

print('\n[done]', flush=True)
