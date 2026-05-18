"""Wave 6 — robustness analysis: which countries are STABLE through global collapses.

Inverzia Wave 5b: namiesto hľadania najsilnejších peer-reactors hľadáme
krajiny, ktoré počas 29 globálnych kolapsov *nevykázali odchýlku* —
pevne pokračovali svojou trajektóriou. „Diamantové ostrovy" globálnej
nestability.

Metóda:
  - Reuse wave5b_all_responses.csv (robust z-scores already computed).
  - Per peer agreguj:
      * n_cases  — počet kolapsov, v ktorých má peer platné z-score
      * med_abs_z, p25, p75, p95 |z_drive| — distribúcia veľkosti odchýlky
      * median z, mean z — systematický smer (ak je |median z| ≈ 0 → žiadny
        systematický posun)
      * IQR z = p75 - p25 — rozptyl reakcií (úzky = predvídateľná stabilita)
      * "robustness composite" = rank(med_abs_z) + rank(IQR_z), nižší = robustnejší
  - Multi-indicator robustness: priemer per-indicator rankov cez
    (drive, A, gamma, H) — krajiny robustné naprieč všetkými.
  - Diagnostic: krajiny ktoré sú robustné AJ NIE-rezonantné (sanity check;
    overiť že nie sú len malé panely s nízkym null-variance).

Výstup:
  - output/wave6_robustness_drive.csv          — rank podľa drive-only
  - output/wave6_robustness_multivariate.csv   — kombinovaný rank cez 4 indikátory
  - output/wave6_robust_country_profile.csv    — top-K detailný profil
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT  = ROOT / 'output'

# ============================================================
df = pd.read_csv(OUT / 'wave5b_all_responses.csv')
print(f'loaded {len(df)} peer-event rows, '
      f'{df.peer.nunique()} unique peers, '
      f'{df.case.nunique()} unique cases', flush=True)

INDICATORS = ['drive_filled','A','gamma_filled','H','eps','kappa']

def aggregate_peer(sub_df, indicator):
    col = f'z_{indicator}'
    v = sub_df[col].dropna()
    if len(v) < 10:
        return None
    return {
        'n_obs': len(v),
        f'med_abs_z': float(v.abs().median()),
        f'mean_abs_z': float(v.abs().mean()),
        f'p75_abs_z': float(v.abs().quantile(0.75)),
        f'p95_abs_z': float(v.abs().quantile(0.95)),
        f'median_z': float(v.median()),
        f'mean_z': float(v.mean()),
        f'iqr_z': float(v.quantile(0.75) - v.quantile(0.25)),
    }

# ============================================================
# Per-indicator robustness tables
# ============================================================
all_tables = {}
for ind in INDICATORS:
    rows = []
    for peer, sub in df.groupby('peer'):
        agg = aggregate_peer(sub, ind)
        if agg is None:
            continue
        agg['peer'] = peer
        rows.append(agg)
    t = pd.DataFrame(rows)
    # Robustness rank: low med_abs_z + low iqr_z = robust
    t['rank_abs'] = t['med_abs_z'].rank()
    t['rank_iqr'] = t['iqr_z'].rank()
    t['robustness_score'] = t['rank_abs'] + t['rank_iqr']
    t = t.sort_values('robustness_score')
    all_tables[ind] = t

# Save drive-only table
t_drive = all_tables['drive_filled'].copy()
t_drive.to_csv(OUT / 'wave6_robustness_drive.csv', index=False)

print('\n=== TOP 20 MOST ROBUST ON DRIVE (n_obs ≥ 25) ===', flush=True)
print(t_drive[t_drive.n_obs >= 25].head(20).to_string(
    index=False, float_format=lambda x: f'{x:7.3f}'))

# ============================================================
# Multivariate robustness across 4 indicators
# ============================================================
peers_4ind = set.intersection(*[set(all_tables[i].peer) for i in
    ['drive_filled','A','gamma_filled','H']])
rows = []
for peer in peers_4ind:
    row = {'peer': peer}
    ranks = []
    for ind in ['drive_filled','A','gamma_filled','H']:
        t = all_tables[ind]
        sub = t[t.peer == peer].iloc[0]
        row[f'med_abs_z_{ind}'] = sub.med_abs_z
        row[f'median_z_{ind}']  = sub.median_z
        row[f'iqr_z_{ind}']     = sub.iqr_z
        row[f'n_obs_{ind}']     = int(sub.n_obs)
        # combined indicator-specific rank
        ranks.append(sub.robustness_score)
    row['min_n_obs'] = min(row[f'n_obs_{ind}'] for ind in
                           ['drive_filled','A','gamma_filled','H'])
    row['multi_rank_sum'] = sum(ranks)
    rows.append(row)
t_multi = pd.DataFrame(rows).sort_values('multi_rank_sum')
t_multi.to_csv(OUT / 'wave6_robustness_multivariate.csv', index=False)

# Filter to peers seen in ≥20 cases on ALL 4 indicators
t_robust = t_multi[t_multi.min_n_obs >= 20].copy().reset_index(drop=True)
print(f'\n=== TOP 20 MULTIVARIATE-ROBUST (min n_obs ≥ 20 across drive/A/γ/H) ===',
      flush=True)
key_cols = ['peer','min_n_obs','multi_rank_sum',
            'med_abs_z_drive_filled','median_z_drive_filled','iqr_z_drive_filled',
            'med_abs_z_A','median_z_A',
            'med_abs_z_gamma_filled','median_z_gamma_filled',
            'med_abs_z_H','median_z_H']
print(t_robust[key_cols].head(20).to_string(
    index=False, float_format=lambda x: f'{x:6.3f}'))

# ============================================================
# Top-K detail per-event profile for the 5 most robust countries
# ============================================================
TOP_K = 8
top_peers = t_robust.head(TOP_K).peer.tolist()
print(f'\n=== DETAIL PROFILE for top-{TOP_K} robust peers ===', flush=True)

profile_rows = []
for peer in top_peers:
    sub = df[df.peer == peer]
    rec = {'peer': peer}
    for ind in ['drive_filled','A','gamma_filled','H']:
        col = f'z_{ind}'
        v = sub[col].dropna()
        rec[f'{ind}_n']      = len(v)
        rec[f'{ind}_p50']    = float(v.median())
        rec[f'{ind}_abs50']  = float(v.abs().median())
        rec[f'{ind}_max_abs']= float(v.abs().max()) if len(v) else np.nan
        # which case caused max |z| (interesting outlier)
        if len(v):
            argmax_idx = sub.loc[v.index, col].abs().idxmax()
            rec[f'{ind}_max_case'] = sub.loc[argmax_idx, 'case']
        else:
            rec[f'{ind}_max_case'] = ''
    profile_rows.append(rec)
df_profile = pd.DataFrame(profile_rows)
df_profile.to_csv(OUT / 'wave6_robust_country_profile.csv', index=False)

for peer in top_peers:
    r = df_profile[df_profile.peer == peer].iloc[0]
    print(f'\n  --- {peer} ---')
    for ind in ['drive_filled','A','gamma_filled','H']:
        print(f'    {ind:<14}  n={int(r[f"{ind}_n"])}  median z={r[f"{ind}_p50"]:+.3f}  '
              f'med|z|={r[f"{ind}_abs50"]:.3f}  max|z|={r[f"{ind}_max_abs"]:.2f}  '
              f'on {r[f"{ind}_max_case"]}')

# ============================================================
# Sanity check: are robust peers just small-panel artifacts?
# ============================================================
print('\n=== SANITY: panel coverage of top-20 robust peers ===', flush=True)
# Compare null_scale_drive_filled distribution between top-20 robust and rest
top20 = t_robust.head(20).peer.tolist()
df_top = df[df.peer.isin(top20)]
df_rest = df[~df.peer.isin(top20) & df.peer.isin(
    t_robust[t_robust.min_n_obs >= 20].peer)]
scale_col = 'null_scale_drive_filled'
print(f'  null_scale_drive in top-20:  median={df_top[scale_col].median():.4f}  '
      f'p25={df_top[scale_col].quantile(0.25):.4f}  '
      f'p75={df_top[scale_col].quantile(0.75):.4f}')
print(f'  null_scale_drive in rest:    median={df_rest[scale_col].median():.4f}  '
      f'p25={df_rest[scale_col].quantile(0.25):.4f}  '
      f'p75={df_rest[scale_col].quantile(0.75):.4f}')
print('  (similar → robustness is real; top-20 having much higher scale → '
      'denominator-driven artefact)')

# Compare regions
print('\n=== TOP-20 ROBUST: regional distribution ===', flush=True)
region_lookup = df[['peer','peer_region']].drop_duplicates().set_index('peer')['peer_region']
top20_regions = pd.Series([region_lookup.get(p, '?') for p in top20]).value_counts()
print(top20_regions.to_string())

print('\n[done]', flush=True)
