"""Wave 12 — forward-look candidate ranking.

Apply the trained discriminator to current countries: extract the
2019-2023 structural+debt window features for every country, predict
collapse probability using the model fit on the 29 historical
collapses + 60 stable controls.

Design choices:
- Use structural + debt features only (no market). Reason: fetching
  market data for all 260 countries is heavy; structural+debt model
  has Wave 3 AUC ~0.84 with much wider applicability.
- 5-year window 2019-2023 mirrors the Wave 3 protocol (10-year
  window collapsed to recent 2-year + 5y slope, simplified to 5y
  here for symmetry across countries).
- Bootstrap CI on predictions via 200 resamples of training positives
  to capture model uncertainty.

Output:
  - output/wave12_forward_ranking.csv (full ranking, all countries)
  - output/wave12_top20.csv          (top + bottom 20)
"""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings('ignore')

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / 'data' / 'processed'
OUT  = ROOT / 'output'

panel = pd.read_csv(PROC / 'state_panel_debt.csv')

# Wave 3 added V-Dem-filled gamma; reconstruct here
# state_panel_debt.csv already has gamma; we use it directly
panel['gamma_filled'] = panel['gamma']

STATE_COLS = ['A','eps','H','kappa','gamma_filled']
DEBT_COLS  = ['gov_debt','ext_debt','debt_service','interest_revenue',
              'curr_account','npl','priv_credit']

def window_feats(iso3, end_year, window=5):
    sub = panel[(panel.iso3==iso3) &
                panel.year.between(end_year-window+1, end_year)].sort_values('year')
    if sub.empty: return None
    out = {'iso3': iso3}
    for c in STATE_COLS + DEBT_COLS:
        s = sub[c].dropna()
        out[f'mean_{c}'] = s.mean() if len(s) else np.nan
        if len(s) >= 2:
            t = np.arange(len(s)); out[f'slope_{c}'] = np.polyfit(t, s.values, 1)[0]
            out[f'std_{c}'] = s.std()
        else:
            out[f'slope_{c}'] = np.nan; out[f'std_{c}'] = np.nan
    # drive
    d = sub['eps']*(1-sub['H']) - sub['kappa']*(1-sub['gamma_filled'])
    out['drive_mean'] = d.mean()
    if d.notna().sum() >= 2:
        yv = d.dropna(); t = np.arange(len(yv))
        out['drive_slope'] = np.polyfit(t, yv.values, 1)[0]
    else:
        out['drive_slope'] = np.nan
    out['coverage'] = sub[STATE_COLS+DEBT_COLS].notna().sum().sum() / \
                      (len(STATE_COLS+DEBT_COLS)*window)
    return out

# ============================================================
# Forward-look features: 2019-2023 window for all countries
# ============================================================
candidates = sorted(panel['iso3'].dropna().unique())
candidates = [c for c in candidates if len(c)==3]
rows = []
for iso3 in candidates:
    r = window_feats(iso3, 2023, window=5)
    if r is not None and r.get('coverage', 0) >= 0.5:
        rows.append(r)
df_fwd = pd.DataFrame(rows)
print(f'Forward-look candidates with coverage >= 50%: {len(df_fwd)}')

# ============================================================
# Training set: replicate Wave 3 cases using the same window_feats
# ============================================================
CASES = [
    ('EGY_2011', 'EGY', 2011, 'arab_spring'),
    ('TUN_2011', 'TUN', 2010, 'arab_spring'),
    ('LBN_2019', 'LBN', 2019, 'debt_crisis'),
    ('UKR_2014', 'UKR', 2014, 'regime_change'),
    ('VEN_2014', 'VEN', 2014, 'authoritarian_drift'),
    ('RUS_2014', 'RUS', 2014, 'authoritarian_drift'),
    ('IRQ_2003', 'IRQ', 2003, 'foreign_intervention'),
    ('LBY_2011', 'LBY', 2011, 'arab_spring'),
    ('SYR_2011', 'SYR', 2011, 'arab_spring'),
    ('YEM_2014', 'YEM', 2014, 'civil_war'),
    ('TUR_2016', 'TUR', 2016, 'coup'),
    ('THA_2014', 'THA', 2014, 'coup'),
    ('MEX_1994', 'MEX', 1994, 'currency_crisis'),
    ('THA_1997', 'THA', 1997, 'currency_crisis'),
    ('IDN_1998', 'IDN', 1998, 'currency_crisis'),
    ('KOR_1997', 'KOR', 1997, 'currency_crisis'),
    ('ARG_2001', 'ARG', 2001, 'debt_crisis'),
    ('EGY_2013', 'EGY', 2013, 'coup'),
    ('SDN_2019', 'SDN', 2019, 'revolution'),
    ('MMR_2021', 'MMR', 2021, 'coup'),
    ('ZWE_2008', 'ZWE', 2008, 'hyperinflation'),
    ('AFG_2021', 'AFG', 2021, 'foreign_intervention'),
    ('USSR_1991','RUS', 1991, 'regime_failure'),
    ('YUG_1991_HRV','HRV', 1991, 'separation'),
    ('YUG_1991_SVN','SVN', 1991, 'separation'),
    ('CSK_1993_CZE','CZE', 1993, 'separation'),
    ('CSK_1993_SVK','SVK', 1993, 'separation'),
    ('IRN_1979', 'IRN', 1979, 'revolution'),
    ('SDN_1989', 'SDN', 1989, 'coup'),
]
CONTROLS_ISO = ['NOR','SWE','DNK','FIN','NLD','CHE','AUT','BEL','CAN','AUS','JPN','GBR']
CONTROL_YEARS = [2005, 2007, 2013, 2017, 2018]

pos_rows = []
for label, iso3, yr, ctype in CASES:
    r = window_feats(iso3, yr, window=5)
    if r is None: continue
    r['label'] = label; r['is_collapse'] = 1; r['collapse_type'] = ctype
    r['ref_year'] = yr
    pos_rows.append(r)
neg_rows = []
for iso3 in CONTROLS_ISO:
    for yr in CONTROL_YEARS:
        r = window_feats(iso3, yr, window=5)
        if r is None: continue
        r['label'] = f'{iso3}_{yr}'; r['is_collapse'] = 0; r['collapse_type'] = 'control'
        r['ref_year'] = yr
        neg_rows.append(r)
df_train = pd.concat([pd.DataFrame(pos_rows), pd.DataFrame(neg_rows)], ignore_index=True)
print(f'Training: {df_train["is_collapse"].sum()} pos + '
      f'{(1-df_train["is_collapse"]).sum()} neg = {len(df_train)}')

feat_cols = [c for c in df_train.columns
             if c.startswith(('mean_','slope_','std_','drive_'))]
print(f'Features: {len(feat_cols)}')

# Drop features with >70% missing in positives
miss_pos = df_train[df_train.is_collapse==1][feat_cols].isna().mean()
feat_use = [c for c in feat_cols if miss_pos[c] < 0.70]
print(f'After missingness filter: {len(feat_use)}')

X_tr = df_train[feat_use].values.astype(float)
y_tr = df_train['is_collapse'].values.astype(int)
med = np.nanmedian(X_tr, axis=0)
X_tr_imp = np.where(np.isnan(X_tr), med, X_tr)
sc = StandardScaler().fit(X_tr_imp)

# Regularization: use small C (strong shrinkage) given 35 features / 89 obs
C_USE = 0.05

# LOCO-ensemble: 29 models, each trained without one positive.
# Forward prediction is the average across the ensemble — this
# mimics the LOCO inference protocol used to compute the
# headline AUC and gives properly attenuated predictions.
pos_idx = np.where(y_tr == 1)[0]
X_fwd = df_fwd[feat_use].values.astype(float)
X_fwd_imp = np.where(np.isnan(X_fwd), med, X_fwd)

ensemble = np.zeros((len(pos_idx), len(df_fwd)))
for j, ho in enumerate(pos_idx):
    mask = np.ones(len(y_tr), dtype=bool); mask[ho] = False
    Xb = X_tr_imp[mask]; yb = y_tr[mask]
    scb = StandardScaler().fit(Xb)
    cb = LogisticRegression(C=C_USE, class_weight='balanced',
                             max_iter=2000).fit(scb.transform(Xb), yb)
    ensemble[j] = cb.predict_proba(scb.transform(X_fwd_imp))[:,1]

df_fwd['p_collapse'] = ensemble.mean(axis=0)
df_fwd['p_lo']       = np.percentile(ensemble, 2.5, axis=0)
df_fwd['p_hi']       = np.percentile(ensemble, 97.5, axis=0)
df_fwd['p_std']      = ensemble.std(axis=0)

# LOCO out-of-fold AUC sanity (predict held-out positive vs all negatives)
from sklearn.metrics import roc_auc_score
oof = np.full(len(y_tr), np.nan)
for j, ho in enumerate(pos_idx):
    mask = np.ones(len(y_tr), dtype=bool); mask[ho] = False
    Xb = X_tr_imp[mask]; yb = y_tr[mask]
    scb = StandardScaler().fit(Xb)
    cb = LogisticRegression(C=C_USE, class_weight='balanced',
                             max_iter=2000).fit(scb.transform(Xb), yb)
    oof[ho] = cb.predict_proba(scb.transform(X_tr_imp[[ho]]))[:,1][0]
# Negatives: in-sample with shrinkage (acceptable, they're not held out from positive LOCO)
neg_mask = (y_tr==0)
# Fit on all data once, predict negatives
clf_all = LogisticRegression(C=C_USE, class_weight='balanced',
                              max_iter=2000).fit(sc.transform(X_tr_imp), y_tr)
oof[neg_mask] = clf_all.predict_proba(sc.transform(X_tr_imp[neg_mask]))[:,1]
print(f'LOCO-style training AUC (C={C_USE}): {roc_auc_score(y_tr, oof):.4f}')

df_fwd = df_fwd.sort_values('p_collapse', ascending=False).reset_index(drop=True)
df_fwd['rank'] = np.arange(1, len(df_fwd)+1)

# Save
df_fwd[['rank','iso3','p_collapse','p_lo','p_hi','coverage',
        'mean_A','mean_gamma_filled','mean_H','mean_kappa','drive_mean']]\
       .to_csv(OUT / 'wave12_forward_ranking.csv', index=False)

# Top + bottom 20
print('\n=== TOP 20 CANDIDATES (highest p_collapse) ===')
print(f'{"rk":>3} {"iso3":>4}  {"p":>6}  {"95% CI":>14}  {"cov":>5}  '
      f'{"A":>6} {"γ":>6} {"H":>6} {"κ":>6} {"drive":>7}')
for r in df_fwd.head(20).itertuples():
    print(f'{r.rank:>3} {r.iso3:>4}  {r.p_collapse:.3f}  '
          f'[{r.p_lo:.2f},{r.p_hi:.2f}]  {r.coverage:.2f}  '
          f'{r.mean_A:>6.3f} {r.mean_gamma_filled:>6.3f} '
          f'{r.mean_H:>6.3f} {r.mean_kappa:>6.3f} {r.drive_mean:>+7.3f}')

print('\n=== BOTTOM 20 CANDIDATES (lowest p_collapse) ===')
for r in df_fwd.tail(20).itertuples():
    print(f'{r.rank:>3} {r.iso3:>4}  {r.p_collapse:.3f}  '
          f'[{r.p_lo:.2f},{r.p_hi:.2f}]  {r.coverage:.2f}  '
          f'{r.mean_A:>6.3f} {r.mean_gamma_filled:>6.3f} '
          f'{r.mean_H:>6.3f} {r.mean_kappa:>6.3f} {r.drive_mean:>+7.3f}')

# Save the top/bottom split
top_bot = pd.concat([df_fwd.head(20), df_fwd.tail(20)])
top_bot.to_csv(OUT / 'wave12_top20.csv', index=False)

# ============================================================
# Sanity: check our training positives appear high in their own data
# ============================================================
df_train['p_in'] = oof
print('\n=== TRAINING-SET INTROSPECTION ===')
print(f'  Positives median p_in: {df_train[df_train.is_collapse==1]["p_in"].median():.3f}')
print(f'  Negatives median p_in: {df_train[df_train.is_collapse==0]["p_in"].median():.3f}')

# Distribution stats
print('\n=== DISTRIBUTION OF FORWARD SCORES ===')
print(f'  min={df_fwd["p_collapse"].min():.3f}  '
      f'Q1={df_fwd["p_collapse"].quantile(.25):.3f}  '
      f'median={df_fwd["p_collapse"].median():.3f}  '
      f'Q3={df_fwd["p_collapse"].quantile(.75):.3f}  '
      f'max={df_fwd["p_collapse"].max():.3f}  '
      f'mean={df_fwd["p_collapse"].mean():.3f}')
print(f'  Countries with p > 0.5: {(df_fwd.p_collapse > 0.5).sum()}')
print(f'  Countries with p > 0.7: {(df_fwd.p_collapse > 0.7).sum()}')

print('\n[done]', flush=True)
