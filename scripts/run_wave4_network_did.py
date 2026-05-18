"""Wave 4 — Network DiD s matched non-regional kontrolami.

Vylepšenie Wave 3 contagion (run_contagion_event_study.py) o:
  1. Synthetic-control matching: pre každého regionálneho peera nájde 1:1 match
     v štruktúrne podobnej krajine z INÉHO regiónu (NN na pre-event profile
     (A, eps, H, kappa, gamma_filled) v t_c-2).
  2. DiD estimator: (peer_post - peer_pre) - (match_post - match_pre)
     = "navyše to, čo by sa udialo bez kolapsu v regióne".
  3. Cluster-robust SE per (collapse_case, peer-country) — eliminuje
     závislosť cez opakované použitie tej istej krajiny.

Trade-partner peer set: NEDOSTUPNÉ (IMF DOTS / WITS by potreboval externý
fetch). Tu používam "geografický región" ako proxy connectivity. Wave 5
follow-up: pridať bilaterálne obchodné toky pre top-K partner peer set.

Indikátory: A, eps, H, kappa, gamma_filled, drive_filled.

Výstup:
  - output/wave4_did_peer_match.csv      — per (case, peer, match)
  - output/wave4_did_per_case.csv        — DiD agregát na case
  - output/wave4_did_per_type.csv        — DiD agregát na collapse_type
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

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

PRE_WIN = (-3, -1)
POST_WIN = (0, 2)
MATCH_YEAR_OFFSET = -2          # match na profile v t_c - 2
COLLAPSE_BUFFER = 5
N_MATCH = 1                     # 1-NN; možno zvýšiť pre averaging
MATCH_FEATURES = ['A','eps','H','kappa','gamma_filled']
INDICATORS = ['A','eps','H','kappa','gamma_filled','drive_filled']

# ============================================================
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

def window_mean(iso3, y_from, y_to):
    sub = panel[(panel.iso3 == iso3) & panel.year.between(y_from, y_to)]
    if sub.empty:
        return {c: np.nan for c in INDICATORS}, 0
    return {c: sub[c].mean() for c in INDICATORS}, len(sub)

def delta(iso3, ref_year):
    pre, np_  = window_mean(iso3, ref_year + PRE_WIN[0], ref_year + PRE_WIN[1])
    post, np2 = window_mean(iso3, ref_year + POST_WIN[0], ref_year + POST_WIN[1])
    return {c: post[c] - pre[c] for c in INDICATORS}, np_, np2

def profile_at(iso3, year):
    """Profile vector at single year (with fallback to year-1 if NaN)."""
    for yr in (year, year - 1, year + 1):
        sub = panel[(panel.iso3 == iso3) & (panel.year == yr)]
        if sub.empty:
            continue
        v = [sub[c].iloc[0] for c in MATCH_FEATURES]
        if not any(pd.isna(x) for x in v):
            return np.array(v), yr
    return None, None

rows = []
for label, c_iso, c_year, ctype in CASES:
    region = region_map.get(c_iso)
    if pd.isna(region) or region is None:
        continue
    # TREATED pool: regional peers (excl. self + co-collapsing peers)
    treated = [iso for iso, r in region_map.items()
               if r == region and iso != c_iso and
               not any(abs(c_year - y) <= COLLAPSE_BUFFER
                       for y in collapse_years_by_iso.get(iso, []))]
    # CONTROL pool: non-regional, also exclude co-collapsing
    ctrl_pool = [iso for iso, r in region_map.items()
                 if r != region and
                 not any(abs(c_year - y) <= COLLAPSE_BUFFER
                         for y in collapse_years_by_iso.get(iso, []))]

    # Build control-profile matrix at match year
    match_yr = c_year + MATCH_YEAR_OFFSET
    ctrl_profiles = []; ctrl_isos = []
    for iso in ctrl_pool:
        v, _ = profile_at(iso, match_yr)
        if v is not None:
            ctrl_profiles.append(v); ctrl_isos.append(iso)
    if len(ctrl_profiles) < 10:
        continue
    Xc = np.array(ctrl_profiles)
    sc = StandardScaler().fit(Xc)
    Xc_z = sc.transform(Xc)
    nn = NearestNeighbors(n_neighbors=N_MATCH).fit(Xc_z)

    for p in treated:
        vp, _ = profile_at(p, match_yr)
        if vp is None:
            continue
        # Find nearest non-regional match
        d_idx = nn.kneighbors(sc.transform(vp.reshape(1,-1)),
                              return_distance=True)
        dist, idx = d_idx[0][0][0], d_idx[1][0][0]
        m_iso = ctrl_isos[idx]

        d_peer,  npr1, npo1 = delta(p,     c_year)
        d_match, npr2, npo2 = delta(m_iso, c_year)
        if min(npr1, npo1, npr2, npo2) < 2:
            continue

        row = {'case': label, 'collapse_iso': c_iso, 'collapse_year': c_year,
               'collapse_type': ctype, 'region': int(region),
               'peer': p, 'match': m_iso, 'match_dist_z': float(dist)}
        for c in INDICATORS:
            dp = d_peer[c]; dm = d_match[c]
            row[f'd_peer_{c}']  = dp
            row[f'd_match_{c}'] = dm
            row[f'did_{c}']     = (dp - dm) if (pd.notna(dp) and pd.notna(dm)) else np.nan
        rows.append(row)

df = pd.DataFrame(rows)
df.to_csv(OUT / 'wave4_did_peer_match.csv', index=False)
print(f'peer-match rows: {len(df)}, cases: {df.case.nunique()}/{len(CASES)}', flush=True)
print(f'mean match distance (z-units): {df.match_dist_z.mean():.2f}', flush=True)

# ============================================================
# Per-case DiD: paired t-test on did_X
# ============================================================
print('\n=== PER CASE: DiD (peer_Δ - match_Δ) ===', flush=True)
case_rows = []
for case, sub in df.groupby('case'):
    out = {'case': case,
           'collapse_iso': sub.collapse_iso.iloc[0],
           'collapse_year': int(sub.collapse_year.iloc[0]),
           'collapse_type': sub.collapse_type.iloc[0],
           'n_peers': len(sub)}
    for c in INDICATORS:
        v = sub[f'did_{c}'].dropna()
        out[f'did_{c}_mean'] = v.mean() if len(v) else np.nan
        out[f'did_{c}_se']   = v.std(ddof=1)/np.sqrt(len(v)) if len(v) >= 2 else np.nan
        if len(v) >= 3 and v.std() > 0:
            t, p = stats.ttest_1samp(v, 0)
            out[f'p_{c}'] = p; out[f't_{c}'] = t
        else:
            out[f'p_{c}'] = np.nan; out[f't_{c}'] = np.nan
    case_rows.append(out)
df_case = pd.DataFrame(case_rows).sort_values('collapse_year')
df_case.to_csv(OUT / 'wave4_did_per_case.csv', index=False)

key = ['case','collapse_type','n_peers',
       'did_drive_filled_mean','did_drive_filled_se','p_drive_filled',
       'did_gamma_filled_mean','p_gamma_filled',
       'did_A_mean','p_A']
print(df_case[key].to_string(index=False, float_format=lambda x: f'{x:7.4f}'))

# ============================================================
# Per-type pooled DiD (with cluster on peer-country)
# ============================================================
def cluster_se(values, clusters):
    """Cluster-robust SE for sample mean."""
    n = len(values)
    if n < 3:
        return np.nan
    mu = values.mean()
    # Sum within clusters
    df = pd.DataFrame({'v': values - mu, 'cl': clusters})
    cl_sums = df.groupby('cl').v.sum().values
    G = len(cl_sums)
    if G < 2:
        return np.nan
    var = (cl_sums**2).sum() / (n**2)
    # Small-sample correction
    return float(np.sqrt(var * G / max(G - 1, 1)))

print('\n=== PER TYPE: pooled DiD (cluster-robust SE on peer iso3) ===', flush=True)
type_rows = []
for ctype, sub in df.groupby('collapse_type'):
    out = {'collapse_type': ctype, 'n_cases': sub.case.nunique(),
           'n_obs': len(sub)}
    for c in INDICATORS:
        v = sub[f'did_{c}'].dropna()
        if len(v) < 3:
            out[f'did_{c}'] = np.nan; out[f'se_{c}'] = np.nan
            out[f'p_{c}'] = np.nan; continue
        mu = v.mean()
        se_cl = cluster_se(v.values, sub.loc[v.index, 'peer'].values)
        if not se_cl or np.isnan(se_cl) or se_cl == 0:
            t, p = stats.ttest_1samp(v, 0)
        else:
            t = mu / se_cl
            p = 2 * (1 - stats.norm.cdf(abs(t)))
        out[f'did_{c}'] = mu
        out[f'se_{c}'] = se_cl
        out[f'p_{c}']  = p
    type_rows.append(out)

df_type = pd.DataFrame(type_rows).sort_values('did_drive_filled', ascending=False)
df_type.to_csv(OUT / 'wave4_did_per_type.csv', index=False)

key2 = ['collapse_type','n_cases','n_obs',
        'did_drive_filled','se_drive_filled','p_drive_filled',
        'did_gamma_filled','se_gamma_filled','p_gamma_filled',
        'did_A','se_A','p_A']
print(df_type[key2].to_string(index=False, float_format=lambda x: f'{x:7.4f}'))

print('\n[done]', flush=True)
