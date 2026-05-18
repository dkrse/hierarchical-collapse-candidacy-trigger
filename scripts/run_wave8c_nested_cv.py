"""Wave 8c — nested CV / feature-selection audit.

Background: Wave 3 reports AUC=0.982 using a 26-feature
market+structural model on n_pos=29. The 26 features are a layer
choice made AFTER inspecting the 49-feature result on the same Wave 3
sample. This is a model-selection step not protected by the outer
LOCO loop.

Audit: re-run LOCO with the feature-layer choice itself nested inside
each fold:
  - On the inner training fold, evaluate four layer combinations on
    inner KFold CV.
  - Pick the best-performing layer config for that outer fold.
  - Score the outer held-out case with that config.
  - Report nested-AUC.

Layer configs evaluated:
  (a) market only
  (b) market + structural
  (c) market + structural + debt
  (d) full (market + structural + debt + trajectory)

Reference: compare nested AUC against the headline AUC=0.982 and the
naive full-49 AUC=0.876.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
OUT  = ROOT / 'output'

feat = pd.read_csv(OUT / 'wave3_features.csv')
print(f'Features: {feat.shape}  positives: {feat["is_collapse"].sum()}')

# Define column groups
mkt_cols = [c for c in feat.columns if any(c.startswith(p)
            for p in ['fx_','oil_','gold_','emb_','vix_','etf_','eq_'])]
st_cols  = [c for c in feat.columns if c.startswith('st_') or c.startswith('drive_')]
debt_cols= [c for c in feat.columns if c.startswith('d_')]
traj_cols= [c for c in feat.columns if c.endswith('_slope') and c not in mkt_cols+st_cols+debt_cols]
# Trajectory = within-window slopes/std, which in this file are absorbed
# in st_slope/st_std/d_slope. So the "trajectory" layer is the slope/std
# subset of structural+debt.
traj_cols = [c for c in st_cols+debt_cols if '_slope' in c or '_std' in c]
level_st  = [c for c in st_cols if c not in traj_cols]
level_dt  = [c for c in debt_cols if c not in traj_cols]

CONFIGS = {
    'market':                mkt_cols,
    'market+structural':     mkt_cols + level_st,
    'market+struct+debt':    mkt_cols + level_st + level_dt,
    'full':                  mkt_cols + st_cols + debt_cols,
}
for k, v in CONFIGS.items():
    print(f'  {k}: {len(v)} features')

y = feat['is_collapse'].values
ids = feat['label'].values
N = len(feat)

def fit_score(X_tr, y_tr, X_te):
    # Median impute on train; columns all-NaN in this fold fall back to 0.
    with np.errstate(all='ignore'):
        med = np.nanmedian(X_tr, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    Xtr = np.where(np.isnan(X_tr), med, X_tr)
    Xte = np.where(np.isnan(X_te), med, X_te)
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(C=1, class_weight='balanced', max_iter=2000)
    clf.fit(sc.transform(Xtr), y_tr)
    return clf.predict_proba(sc.transform(Xte))[:,1]

def inner_cv_score(X, y, n_splits=5, seed=42):
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = np.zeros(len(y))
    for tr, te in kf.split(X):
        oof[te] = fit_score(X[tr], y[tr], X[te])
    try:
        return roc_auc_score(y, oof)
    except Exception:
        return np.nan

# ============================================================
# Naive (non-nested) AUC for reference, per config
# ============================================================
print('\n=== NAIVE LOCO PER CONFIG (no nested selection) ===')
naive_results = {}
for cfg, cols in CONFIGS.items():
    X = feat[cols].values.astype(float)
    pos_idx = np.where(y==1)[0]
    neg_idx = np.where(y==0)[0]
    oof = np.zeros(len(y)) * np.nan
    rng = np.random.default_rng(42)
    for i in pos_idx:
        mask = np.arange(N) != i
        # Fold negatives via 5-fold to keep training proportional
        kf = KFold(n_splits=5, shuffle=True, random_state=42)
        # Simple LOCO: train on all-but-i, predict i
        Xtr, Xte = X[mask], X[[i]]
        ytr      = y[mask]
        oof[i]   = fit_score(Xtr, ytr, Xte)[0]
    # For negatives, KFold among negatives
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    for tr_n, te_n in kf.split(neg_idx):
        tr_global = np.concatenate([pos_idx, neg_idx[tr_n]])
        te_global = neg_idx[te_n]
        oof[te_global] = fit_score(X[tr_global], y[tr_global], X[te_global])
    auc = roc_auc_score(y, oof)
    naive_results[cfg] = auc
    print(f'  {cfg:<22} AUC = {auc:.4f}')

# ============================================================
# Nested CV: pick config per outer fold via inner CV on training data
# ============================================================
print('\n=== NESTED LOCO (config selected per outer fold) ===')
pos_idx = np.where(y==1)[0]
neg_idx = np.where(y==0)[0]
oof = np.zeros(len(y)) * np.nan
chosen = []

# Outer: LOCO on positives
for i in pos_idx:
    mask = np.arange(N) != i
    inner_y = y[mask]
    # Choose best config on inner data via 5-fold
    best_cfg, best_auc = None, -np.inf
    for cfg, cols in CONFIGS.items():
        Xtr = feat.loc[mask, cols].values.astype(float)
        a = inner_cv_score(Xtr, inner_y, n_splits=5)
        if a > best_auc:
            best_auc = a; best_cfg = cfg
    chosen.append({'held_out': ids[i], 'cfg': best_cfg, 'inner_auc': best_auc})
    cols = CONFIGS[best_cfg]
    Xtr = feat.loc[mask, cols].values.astype(float)
    Xte = feat.iloc[[i]][cols].values.astype(float)
    oof[i] = fit_score(Xtr, y[mask], Xte)[0]

# Negatives: fold among negatives, choose config inner-fold-wise on training data
kf = KFold(n_splits=5, shuffle=True, random_state=42)
for tr_n, te_n in kf.split(neg_idx):
    tr_global = np.concatenate([pos_idx, neg_idx[tr_n]])
    te_global = neg_idx[te_n]
    inner_y = y[tr_global]
    best_cfg, best_auc = None, -np.inf
    for cfg, cols in CONFIGS.items():
        Xtr = feat.loc[tr_global, cols].values.astype(float)
        a = inner_cv_score(Xtr, inner_y, n_splits=5)
        if a > best_auc:
            best_auc = a; best_cfg = cfg
    cols = CONFIGS[best_cfg]
    Xtr = feat.loc[tr_global, cols].values.astype(float)
    Xte = feat.loc[te_global, cols].values.astype(float)
    oof[te_global] = fit_score(Xtr, y[tr_global], Xte)

nested_auc = roc_auc_score(y, oof)
print(f'\n  Nested LOCO AUC = {nested_auc:.4f}')

# Permutation null
def perm_null(y, oof_pred, n=2000, seed=7):
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(n):
        yp = rng.permutation(y)
        null.append(roc_auc_score(yp, oof_pred))
    return np.array(null)
null = perm_null(y, oof, n=2000)
print(f'  Permutation null mean={null.mean():.3f}, p(>= obs) = {(null >= nested_auc).mean():.4f}')

# Bootstrap 95% CI
rng = np.random.default_rng(7)
boots = []
for _ in range(2000):
    idx = rng.integers(0, N, N)
    try:
        boots.append(roc_auc_score(y[idx], oof[idx]))
    except Exception:
        pass
lo, hi = np.percentile(boots, [2.5, 97.5])
print(f'  Bootstrap 95% CI: [{lo:.3f}, {hi:.3f}]')

# Config selection distribution
ch = pd.DataFrame(chosen)
print('\n=== INNER-FOLD CONFIG CHOICE FREQUENCY ===')
print(ch['cfg'].value_counts())

ch.to_csv(OUT / 'wave8c_nested_choices.csv', index=False)
pd.DataFrame({'label': ids, 'y': y, 'p_oof': oof})\
  .to_csv(OUT / 'wave8c_nested_predictions.csv', index=False)
pd.DataFrame([
    {'spec':k,'auc':v} for k,v in naive_results.items()
] + [{'spec':'NESTED','auc':nested_auc}]).to_csv(OUT / 'wave8c_summary.csv', index=False)

print('\n[done]', flush=True)
