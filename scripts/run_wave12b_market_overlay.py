"""Wave 12b — market overlay for forward-look candidates.

Adds the market layer (equity, FX, oil, gold, EMB, VIX) to the
Wave 12 structural+debt-only forward-look. Refines the saturated
top-20 ranking by combining all four layers where data is available.

Strategy:
1. Define ticker map for as many top-40 forward candidates + bottom-20
   as have liquid equity / FX data on yfinance.
2. Fetch 2019-2023 daily close for each ticker.
3. Compute window features (return, vol, drawdown, slope, vol ratio)
   exactly as Wave 3.
4. Retrain the 4-layer logistic regression on Wave 3 sample
   (29 pos + 60 neg) and predict refined p_collapse for the subset
   of forward candidates with market coverage.
5. Compare against Wave 12 structural-only ranking; report which
   candidates retain top-tier status under the full model and which
   drop.

Output: output/wave12b_market_refined.csv
"""
from pathlib import Path
import time
import warnings
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

warnings.filterwarnings('ignore')

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / 'data' / 'processed'
OUT  = ROOT / 'output'
MK   = ROOT / 'data' / 'raw' / 'markets'
MK.mkdir(parents=True, exist_ok=True)

# ============================================================
# Ticker map for forward candidates with available market data
# ISO3 -> (equity_idx, fx_vs_usd, regional_etf)
# ============================================================
FWD_TICKERS = {
    # Top-20 candidates with market data
    'BHR': (None,        'BHDUSD=X', 'GAF'),
    'IND': ('^BSESN',    'INRUSD=X', 'EEM'),
    'LBN': (None,        'LBPUSD=X', 'GAF'),
    'PAN': (None,        None,       'ILF'),  # USD-pegged
    'MOZ': (None,        'MZNUSD=X', None),
    'ZMB': (None,        'ZMWUSD=X', None),
    'HND': (None,        'HNLUSD=X', 'ILF'),
    'AGO': (None,        'AOAUSD=X', None),
    'PER': ('^SPBLPGPT', 'PENUSD=X', 'ILF'),
    'TJK': (None,        'TJSUSD=X', None),
    'GTM': (None,        'GTQUSD=X', 'ILF'),
    'BWA': (None,        'BWPUSD=X', None),
    # Mid-rank checks (for cross-validation)
    'TUR': ('XU100.IS',  'TRYUSD=X', 'EEM'),
    'EGY': ('^CASE30',   'EGPUSD=X', 'GAF'),
    'PAK': ('^KSE',      'PKRUSD=X', 'EEM'),
    'ZAF': ('^J203.JO',  'ZARUSD=X', 'EEM'),
    'ARG': ('^MERV',     'ARSUSD=X', 'ILF'),
    'BRA': ('^BVSP',     'BRLUSD=X', 'ILF'),
    'MEX': ('^MXX',      'MXNUSD=X', 'ILF'),
    'IDN': ('^JKSE',     'IDRUSD=X', 'EEM'),
    'THA': ('^SET.BK',   'THBUSD=X', 'EEM'),
    'MYS': ('^KLSE',     'MYRUSD=X', 'EEM'),
    # Bottom checks
    'USA': ('^GSPC',     None,       None),
    'GBR': ('^FTSE',     'GBPUSD=X', None),
    'DEU': ('^GDAXI',    'EURUSD=X', None),
    'JPN': ('^N225',     'JPYUSD=X', None),
    'AUS': ('^AXJO',     'AUDUSD=X', None),
    'NLD': (None,        'EURUSD=X', None),
    'DNK': (None,        'DKKUSD=X', None),
    'NOR': (None,        'NOKUSD=X', None),
    'SWE': (None,        'SEKUSD=X', None),
    'CHE': ('^SSMI',     'CHFUSD=X', None),
    'SGP': ('^STI',      'SGDUSD=X', None),
    'HKG': ('^HSI',      'HKDUSD=X', None),
}
GLOBAL = ['CL=F','GC=F','EMB','^VIX']
ALL_TICKERS = set(GLOBAL)
for iso3, (eq, fx, etf) in FWD_TICKERS.items():
    for t in (eq, fx, etf):
        if t: ALL_TICKERS.add(t)

# ============================================================
# Fetch
# ============================================================
def fname(t):
    return MK / f'{t.replace(chr(94),"_").replace("=","_").replace(".","_")}.parquet'

def fetch(t, start='1995-01-01', end='2024-12-31'):
    fp = fname(t)
    if fp.exists():
        try:
            d = pd.read_parquet(fp)
            return d
        except Exception:
            pass
    for att in range(3):
        try:
            d = yf.download(t, start=start, end=end, progress=False,
                            auto_adjust=True, threads=False)
            if d is None or d.empty: return None
            if isinstance(d.columns, pd.MultiIndex):
                d.columns = d.columns.get_level_values(0)
            d = d[['Close']].rename(columns={'Close': t}).dropna()
            d.to_parquet(fp)
            return d
        except Exception:
            time.sleep(2 * (att+1))
    return None

print(f'Fetching {len(ALL_TICKERS)} tickers...')
prices = {}
for t in sorted(ALL_TICKERS):
    d = fetch(t)
    status = f'{len(d)} rows' if d is not None else 'FAIL'
    print(f'  {t:14s} {status}')
    if d is not None: prices[t] = d

# ============================================================
# Window-feature computation (mirror of run_wave3 window_signals)
# ============================================================
def window_signals(t, ref_date, years=2):
    if t is None or t not in prices: return {}
    df = prices[t]; df.index = pd.to_datetime(df.index)
    end = pd.Timestamp(ref_date) - pd.Timedelta(days=1)
    start = end - pd.Timedelta(days=int(365.25 * years))
    s = df.loc[start:end, t].dropna()
    if len(s) < 60: return {}
    logp = np.log(s); r = logp.diff().dropna()
    cummax = s.cummax(); dd = (s/cummax-1).min()
    ty = (logp.index - logp.index[0]).days.values / 365.25
    slope = np.polyfit(ty, logp.values, 1)[0] if len(ty) > 5 else np.nan
    half = len(r) // 2
    vol_f = r.iloc[:half].std()*np.sqrt(252)
    vol_l = r.iloc[half:].std()*np.sqrt(252)
    return {
        'ret_total':    float(logp.iloc[-1] - logp.iloc[0]),
        'vol_realized': float(r.std()*np.sqrt(252)),
        'max_drawdown': float(dd),
        'trend_slope':  float(slope),
        'vol_ratio':    float(vol_l/vol_f) if vol_f > 0 else np.nan,
    }

def market_row(iso3, ref_date):
    eq, fx, etf = FWD_TICKERS.get(iso3, (None, None, None))
    row = {}
    for key, t in [('eq', eq), ('etf', etf), ('fx', fx),
                   ('oil', 'CL=F'), ('gold', 'GC=F'),
                   ('emb', 'EMB'), ('vix', '^VIX')]:
        for k, v in window_signals(t, ref_date).items():
            row[f'{key}_{k}'] = v
    return row

# ============================================================
# Load Wave 3 features (for training) + Wave 12 structural features
# ============================================================
df_train_w3 = pd.read_csv(OUT / 'wave3_features.csv')
# We need same feature names; reconstruct training market features
# from cached prices using window_signals at ref_year
print(f'\nWave 3 training rows: {len(df_train_w3)} '
      f'(positives {df_train_w3.is_collapse.sum()})')

# We already have wave3_features.csv with market features pre-computed
# (the Wave 3 run did this). Just use those for training.

# Wave 12 structural features for current 2019-2023 forward
fwd_full = pd.read_csv(OUT / 'wave12_forward_ranking.csv')
# Need to recompute structural+debt window for 2019-2023 with same
# column names as Wave 3
# Wave 3 uses st_mean_X, st_slope_X, st_std_X, d_mean_X, d_slope_X, drive_*
panel = pd.read_csv(PROC / 'state_panel_debt.csv')
panel['gamma_filled'] = panel['gamma']
STATE_COLS = ['A','eps','H','kappa','gamma_filled']
DEBT_COLS  = ['gov_debt','ext_debt','debt_service','interest_revenue',
              'curr_account','npl','priv_credit']

def w3_window_stats(iso3, ref_year, years=2):
    sub = panel[(panel.iso3==iso3) &
                panel.year.between(ref_year-years, ref_year-1)].sort_values('year')
    if sub.empty: return None
    out = {}
    for c in STATE_COLS:
        out[f'st_mean_{c}'] = sub[c].mean()
        s = sub[c].dropna()
        if len(s) >= 2:
            t = np.arange(len(s))
            out[f'st_slope_{c}'] = np.polyfit(t, s.values, 1)[0]
            out[f'st_std_{c}']   = s.std()
        else:
            out[f'st_slope_{c}'] = np.nan
            out[f'st_std_{c}']   = np.nan
    for c in DEBT_COLS:
        out[f'd_mean_{c}'] = sub[c].mean()
        s = sub[c].dropna()
        if len(s) >= 2:
            t = np.arange(len(s))
            out[f'd_slope_{c}'] = np.polyfit(t, s.values, 1)[0]
        else:
            out[f'd_slope_{c}'] = np.nan
    d = sub['eps']*(1-sub['H']) - sub['kappa']*(1-sub['gamma_filled'])
    out['drive_mean'] = d.mean()
    yv = d.dropna()
    if len(yv) >= 2:
        out['drive_slope'] = np.polyfit(np.arange(len(yv)), yv.values, 1)[0]
    else:
        out['drive_slope'] = np.nan
    return out

# Build forward feature rows for countries with market coverage
fwd_rows = []
for iso3 in FWD_TICKERS:
    st = w3_window_stats(iso3, 2024, years=2)  # 2022-2023 (2 years to match Wave 3 window_stats)
    if st is None: continue
    mk = market_row(iso3, '2024-01-01')
    row = {'iso3': iso3, **st, **mk}
    fwd_rows.append(row)
fwd = pd.DataFrame(fwd_rows)
print(f'\nForward candidates with structural+market coverage: {len(fwd)}')

# Align columns with Wave 3 training
shared_feat = [c for c in df_train_w3.columns
               if c not in ['label','ref_date','iso3','ref_year',
                            'collapse_type','is_collapse']
               and c in fwd.columns]
print(f'Shared features: {len(shared_feat)}')

# Missingness filter (>70% missing in positives)
miss_pos = df_train_w3[df_train_w3.is_collapse==1][shared_feat].isna().mean()
feat_use = [c for c in shared_feat if miss_pos[c] < 0.70]
print(f'After miss filter: {len(feat_use)}')

# ============================================================
# Train 4-layer model on Wave 3 training, predict forward
# ============================================================
X_tr = df_train_w3[feat_use].values.astype(float)
y_tr = df_train_w3['is_collapse'].values.astype(int)
med = np.nanmedian(X_tr, axis=0)
X_tr_imp = np.where(np.isnan(X_tr), med, X_tr)
sc = StandardScaler().fit(X_tr_imp)
C_USE = 0.05

# LOCO-ensemble forward predictions
X_fwd = fwd[feat_use].values.astype(float)
X_fwd_imp = np.where(np.isnan(X_fwd), med, X_fwd)

pos_idx = np.where(y_tr==1)[0]
ensemble = np.zeros((len(pos_idx), len(fwd)))
for j, ho in enumerate(pos_idx):
    mask = np.ones(len(y_tr), dtype=bool); mask[ho] = False
    Xb = X_tr_imp[mask]; yb = y_tr[mask]
    scb = StandardScaler().fit(Xb)
    cb = LogisticRegression(C=C_USE, class_weight='balanced',
                             max_iter=2000).fit(scb.transform(Xb), yb)
    ensemble[j] = cb.predict_proba(scb.transform(X_fwd_imp))[:,1]

fwd['p_collapse_4layer'] = ensemble.mean(axis=0)
fwd['p_lo']  = np.percentile(ensemble, 2.5, axis=0)
fwd['p_hi']  = np.percentile(ensemble, 97.5, axis=0)

# LOCO AUC for sanity (on training set)
oof = np.full(len(y_tr), np.nan)
for j, ho in enumerate(pos_idx):
    mask = np.ones(len(y_tr), dtype=bool); mask[ho] = False
    Xb = X_tr_imp[mask]; yb = y_tr[mask]
    scb = StandardScaler().fit(Xb)
    cb = LogisticRegression(C=C_USE, class_weight='balanced',
                             max_iter=2000).fit(scb.transform(Xb), yb)
    oof[ho] = cb.predict_proba(scb.transform(X_tr_imp[[ho]]))[:,1][0]
neg_mask = (y_tr==0)
clf_all = LogisticRegression(C=C_USE, class_weight='balanced',
                              max_iter=2000).fit(sc.transform(X_tr_imp), y_tr)
oof[neg_mask] = clf_all.predict_proba(sc.transform(X_tr_imp[neg_mask]))[:,1]
print(f'\n4-layer LOCO-style training AUC (C={C_USE}): {roc_auc_score(y_tr, oof):.4f}')

# Join with Wave 12 structural-only score
w12 = fwd_full[['iso3','p_collapse','rank']].rename(
       columns={'p_collapse':'p_collapse_structural','rank':'rank_struct'})
out_df = fwd.merge(w12, on='iso3', how='left')
out_df['rank_4layer'] = out_df['p_collapse_4layer'].rank(ascending=False).astype(int)
out_df['delta_p'] = out_df['p_collapse_4layer'] - out_df['p_collapse_structural']
out_df = out_df.sort_values('p_collapse_4layer', ascending=False).reset_index(drop=True)

print('\n=== REFINED 4-LAYER FORWARD-LOOK (countries with market data) ===')
print(f'{"rk4":>4} {"rk_s":>5} {"iso3":>4}  {"p_4lay":>7}  {"p_str":>7}  '
      f'{"delta":>7}  {"95%CI":>14}')
for r in out_df.itertuples():
    print(f'{r.rank_4layer:>4} {r.rank_struct:>5} {r.iso3:>4}  '
          f'{r.p_collapse_4layer:.4f}   {r.p_collapse_structural:.4f}   '
          f'{r.delta_p:+.4f}  [{r.p_lo:.2f},{r.p_hi:.2f}]')

# Save
out_df[['rank_4layer','iso3','p_collapse_4layer','p_lo','p_hi',
        'rank_struct','p_collapse_structural','delta_p']]\
       .to_csv(OUT / 'wave12b_market_refined.csv', index=False)

# Distribution stats
print('\n=== DISTRIBUTION COMPARISON (subset with market data) ===')
print(f'  4-layer:    min={out_df.p_collapse_4layer.min():.3f}  '
      f'median={out_df.p_collapse_4layer.median():.3f}  '
      f'max={out_df.p_collapse_4layer.max():.3f}')
print(f'  Structural: min={out_df.p_collapse_structural.min():.3f}  '
      f'median={out_df.p_collapse_structural.median():.3f}  '
      f'max={out_df.p_collapse_structural.max():.3f}')

print('\n=== TOP MOVERS (largest delta) ===')
for r in out_df.reindex(out_df['delta_p'].abs().sort_values(ascending=False).index).head(10).itertuples():
    direction = 'UP' if r.delta_p > 0 else 'DOWN'
    print(f'  {r.iso3:>4} {direction:<5}  '
          f'4-lay={r.p_collapse_4layer:.3f}  struct={r.p_collapse_structural:.3f}  '
          f'delta={r.delta_p:+.3f}')

print('\n[done]', flush=True)
