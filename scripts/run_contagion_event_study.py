"""Contagion event study (Option A — regional susedstvo, after-only window).

Otázka: ked v krajine c v case t_c nastane kolaps, ako reagujú jej regionálni
susedia v [t_c, t_c+2y] oproti [t_c-3y, t_c-1y]? Je odpoveď silnejšia než
v "null" oknách (rovnaký peer okolo náhodných stable rokov)?

Metóda:
  - peer = krajina v rovnakom HT-regióne ako collapse-case (s výnimkou self
    a iných currently-collapsing peers v okne ±5y).
  - pre-window: priemer indikátora cez roky [t_c-3, t_c-1]
  - post-window: priemer cez [t_c+0, t_c+2]
  - delta = post - pre
  - null: ten istý peer, 5 náhodných referenčných rokov z 1965-2018, vyhnúť
    sa jeho vlastným ±5y oknám okolo collapse cases.

Indikátory: A, eps, H, kappa, gamma_filled, drive_filled.

Štatistika: paired t-test (delta_collapse - delta_null), per case + per type.

Výstup:
  - output/contagion_peer_response.csv  — per (case, peer)
  - output/contagion_per_case.csv       — agregát na kolaps
  - output/contagion_per_type.csv       — agregát na collapse_type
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
# Cases (same as Wave 3) — collapse country + ref_year + type
# ============================================================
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

HT_REGION_NAMES = {
    1: 'EasternEur_postSoviet', 2: 'LatinAmerica', 3: 'NAfrica_ME',
    4: 'SubSaharanAfrica', 5: 'WesternEur_NAm', 6: 'EastAsia',
    7: 'SoutheastAsia', 8: 'SouthAsia', 9: 'Pacific', 10: 'Caribbean',
}

PRE_WIN = (-3, -1)     # pre-event mean window (inclusive)
POST_WIN = (0, 2)      # post-event (after-only, per user spec)
NULL_N_REFS = 5        # null-reference years per peer
NULL_BUFFER = 5        # exclude peer's own collapses ±N years from null sampling
INDICATORS = ['A', 'eps', 'H', 'kappa', 'gamma_filled']

# ============================================================
# Load + augment panel
# ============================================================
panel = pd.read_csv(PROC / 'state_panel_debt.csv')
qog = pd.read_csv(RAW / 'qog' / 'qog_bas_ts.csv',
                  usecols=['ccodealp','year','vdem_corr','ht_region'],
                  low_memory=False).rename(columns={'ccodealp':'iso3'})
panel = panel.merge(qog, on=['iso3','year'], how='left')
panel['gamma_filled'] = panel['gamma'].fillna(panel['vdem_corr'])
panel['drive_filled'] = panel['eps'] * (1 - panel['H']) - panel['kappa'] * (1 - panel['gamma_filled'])

# Country-level region (mode across years, robust to gaps)
region_map = (panel.dropna(subset=['ht_region'])
              .groupby('iso3')['ht_region']
              .agg(lambda s: s.mode().iloc[0] if len(s.mode()) > 0 else np.nan)
              .to_dict())
print(f'region coverage: {len(region_map)} iso3 mapped', flush=True)

# Map of "this iso3 was a collapse case at year(s) Y" — to mask null sampling
collapse_years_by_iso = {}
for label, iso, yr, _ in CASES:
    collapse_years_by_iso.setdefault(iso, []).append(yr)

INDS = INDICATORS + ['drive_filled']

def window_mean(iso3, y_from, y_to):
    """Mean of indicators in inclusive year window."""
    sub = panel[(panel.iso3 == iso3) & panel.year.between(y_from, y_to)]
    if sub.empty:
        return {c: np.nan for c in INDS}, 0
    return {c: sub[c].mean() for c in INDS}, len(sub)

def delta_around(iso3, ref_year):
    """post[ref+0..+2] - pre[ref-3..-1] for indicators. Returns dict + n_pre/n_post."""
    pre, n_pre = window_mean(iso3, ref_year + PRE_WIN[0], ref_year + PRE_WIN[1])
    post, n_post = window_mean(iso3, ref_year + POST_WIN[0], ref_year + POST_WIN[1])
    return ({c: post[c] - pre[c] for c in INDS}, n_pre, n_post)

# ============================================================
# Compute per (case, peer) deltas + null
# ============================================================
rng = np.random.default_rng(42)
NULL_REF_RANGE = (1965, 2018)

rows = []
for label, c_iso, c_year, ctype in CASES:
    region = region_map.get(c_iso, np.nan)
    if pd.isna(region):
        print(f'  skip {label}: no region', flush=True); continue
    peers = [iso for iso, r in region_map.items()
             if r == region and iso != c_iso]
    # Drop peers who themselves collapsed within ±5y of c_year
    peers = [p for p in peers
             if not any(abs(c_year - y) <= NULL_BUFFER
                        for y in collapse_years_by_iso.get(p, []))]

    for p in peers:
        d_collapse, n_pre, n_post = delta_around(p, c_year)
        if n_pre < 2 or n_post < 2:
            continue
        # Null sampling: pick NULL_N_REFS years for this peer, excluding
        # both its own collapse buffers AND any case collapse buffer
        forbidden = set()
        for y in collapse_years_by_iso.get(p, []):
            forbidden.update(range(y - NULL_BUFFER, y + NULL_BUFFER + 1))
        # also avoid the current event window itself
        forbidden.update(range(c_year - NULL_BUFFER, c_year + NULL_BUFFER + 1))
        valid = [y for y in range(NULL_REF_RANGE[0], NULL_REF_RANGE[1] + 1)
                 if y not in forbidden]
        if len(valid) < NULL_N_REFS:
            continue
        ref_years = rng.choice(valid, NULL_N_REFS, replace=False)
        null_deltas = []
        for ry in ref_years:
            d_n, npp, npo = delta_around(p, int(ry))
            if npp >= 2 and npo >= 2:
                null_deltas.append(d_n)
        if len(null_deltas) < 3:
            continue
        null_mean = {c: np.nanmean([d[c] for d in null_deltas]) for c in INDS}
        null_std  = {c: np.nanstd([d[c] for d in null_deltas], ddof=1)
                     if sum(not np.isnan(d[c]) for d in null_deltas) >= 2 else np.nan
                     for c in INDS}

        row = {'case': label, 'collapse_iso': c_iso, 'collapse_year': c_year,
               'collapse_type': ctype, 'region_id': region,
               'region': HT_REGION_NAMES.get(int(region), str(region)),
               'peer': p, 'n_null_obs': len(null_deltas)}
        for c in INDS:
            row[f'd_{c}']          = d_collapse[c]
            row[f'null_mean_{c}']  = null_mean[c]
            row[f'null_std_{c}']   = null_std[c]
            row[f'z_{c}']          = ((d_collapse[c] - null_mean[c]) / null_std[c]
                                       if null_std[c] and null_std[c] > 0
                                       else np.nan)
        rows.append(row)

df = pd.DataFrame(rows)
df.to_csv(OUT / 'contagion_peer_response.csv', index=False)
print(f'\npeer-response rows: {len(df)}', flush=True)
print(f'cases covered: {df.case.nunique()}/{len(CASES)}', flush=True)

# ============================================================
# Aggregate per case
# ============================================================
print('\n=== PER CASE: mean peer Δ vs null (paired t over peers) ===', flush=True)
case_rows = []
for case, sub in df.groupby('case'):
    out = {'case': case,
           'collapse_iso': sub.collapse_iso.iloc[0],
           'collapse_year': int(sub.collapse_year.iloc[0]),
           'collapse_type': sub.collapse_type.iloc[0],
           'region': sub.region.iloc[0],
           'n_peers': len(sub)}
    for c in INDS:
        d = sub[f'd_{c}'].dropna()
        n = sub[f'null_mean_{c}'].dropna()
        out[f'd_{c}_mean'] = d.mean() if len(d) > 0 else np.nan
        out[f'null_{c}_mean'] = n.mean() if len(n) > 0 else np.nan
        # paired t-test: per-peer (d - null_mean)
        paired = (sub[f'd_{c}'] - sub[f'null_mean_{c}']).dropna()
        if len(paired) >= 3 and paired.std() > 0:
            t, p = stats.ttest_1samp(paired, 0)
            out[f'p_{c}'] = p
            out[f't_{c}'] = t
        else:
            out[f'p_{c}'] = np.nan; out[f't_{c}'] = np.nan
    case_rows.append(out)

df_case = pd.DataFrame(case_rows).sort_values('collapse_year')
df_case.to_csv(OUT / 'contagion_per_case.csv', index=False)

# Pretty print key columns
key_cols = ['case','collapse_type','n_peers','d_drive_filled_mean',
            'null_drive_filled_mean','p_drive_filled',
            'd_gamma_filled_mean','p_gamma_filled',
            'd_A_mean','p_A']
print(df_case[key_cols].to_string(index=False, float_format=lambda x: f'{x:7.4f}'))

# ============================================================
# Aggregate per type
# ============================================================
print('\n=== PER COLLAPSE TYPE: pooled peer responses ===', flush=True)
type_rows = []
for ctype, sub in df.groupby('collapse_type'):
    out = {'collapse_type': ctype, 'n_cases': sub.case.nunique(),
           'n_peer_obs': len(sub)}
    for c in INDS:
        paired = (sub[f'd_{c}'] - sub[f'null_mean_{c}']).dropna()
        out[f'd_{c}_mean']    = sub[f'd_{c}'].mean()
        out[f'null_{c}_mean'] = sub[f'null_mean_{c}'].mean()
        out[f'contagion_{c}'] = paired.mean()
        if len(paired) >= 5 and paired.std() > 0:
            t, p = stats.ttest_1samp(paired, 0)
            out[f'p_{c}'] = p; out[f't_{c}'] = t
        else:
            out[f'p_{c}'] = np.nan; out[f't_{c}'] = np.nan
    type_rows.append(out)
df_type = pd.DataFrame(type_rows).sort_values('contagion_drive_filled', ascending=False)
df_type.to_csv(OUT / 'contagion_per_type.csv', index=False)

key_cols2 = ['collapse_type','n_cases','n_peer_obs',
             'contagion_drive_filled','p_drive_filled',
             'contagion_gamma_filled','p_gamma_filled',
             'contagion_A','p_A']
print(df_type[key_cols2].to_string(index=False, float_format=lambda x: f'{x:7.4f}'))

print('\n[done]', flush=True)
