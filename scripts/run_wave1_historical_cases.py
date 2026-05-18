"""Wave 1: add MEX 1994, THA 1997, IDN 1998, KOR 1997, ARG 2001 to CASES.

Tests robustness of AUC=0.90 result with n_pos=17 instead of 12.
Downloads missing tickers (ARS, KRW, ^MERV, ^KS11) with short timeout.
"""
import time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
RAW_M = ROOT / 'data' / 'raw' / 'markets'
OUT   = ROOT / 'output'
PROC  = ROOT / 'data' / 'processed'

# Existing cases (from §11.5) + 5 new historical EM crises
CASES = [
    ('EGY_2011','Egypt',    '2011-01-25','^CASE30','EGPUSD=X','GAF','EGY'),
    ('TUN_2011','Tunisia',  '2010-12-17','^TUNINDEX','TNDUSD=X','GAF','TUN'),
    ('LBN_2019','Lebanon',  '2019-10-17',None,'LBPUSD=X','GAF','LBN'),
    ('UKR_2014','Ukraine',  '2014-02-22',None,'UAHUSD=X','RSX','UKR'),
    ('VEN_2014','Venezuela','2014-02-12',None,None,'ILF','VEN'),
    ('RUS_2014','Russia',   '2014-03-01','IMOEX.ME','RUBUSD=X','RSX','RUS'),
    ('IRQ_2003','Iraq',     '2003-03-20',None,None,None,'IRQ'),
    ('LBY_2011','Libya',    '2011-02-17',None,None,'GAF','LBY'),
    ('SYR_2011','Syria',    '2011-03-15',None,None,'GAF','SYR'),
    ('YEM_2014','Yemen',    '2014-09-21',None,None,'GAF','YEM'),
    ('THA_2014','Thailand-coup',     '2014-05-22','^SET.BK','THBUSD=X','EEM','THA'),
    ('TUR_2016','Turkey-coup-attempt','2016-07-15','XU100.IS','TRYUSD=X','EEM','TUR'),
    # === Wave 1 — 5 historical EM financial crises ===
    ('MEX_1994','Mexico-Tequila',   '1994-12-20','^MXX',  'MXNUSD=X','EEM','MEX'),
    ('THA_1997','Thailand-AsianFC', '1997-07-02','^SET.BK','THBUSD=X','EEM','THA'),
    ('IDN_1998','Indonesia-Suharto','1998-05-21','^JKSE', 'IDRUSD=X','EEM','IDN'),
    ('KOR_1997','Korea-IMF',        '1997-11-21','^KS11', 'KRWUSD=X','EEM','KOR'),
    ('ARG_2001','Argentina-default','2001-12-20','^MERV', 'ARSUSD=X','ILF','ARG'),
]
CONTROLS = [
    ('USA','^GSPC',None,None,'USA'),('UK','^FTSE','GBPUSD=X',None,'GBR'),
    ('Germany','^GDAXI','EURUSD=X',None,'DEU'),('Japan','^N225','JPYUSD=X',None,'JPN'),
    ('Australia','^AXJO','AUDUSD=X',None,'AUS'),('SaudiAr','^TASI.SR',None,None,'SAU'),
    ('Malaysia','^KLSE','MYRUSD=X',None,'MYS'),('Indonesia','^JKSE','IDRUSD=X',None,'IDN'),
    ('Brazil','^BVSP','BRLUSD=X',None,'BRA'),('Mexico','^MXX','MXNUSD=X',None,'MEX'),
    ('SouthAfrica','^J203.JO','ZARUSD=X',None,'ZAF'),('India','^BSESN','INRUSD=X',None,'IND'),
]
CONTROL_REF_YEARS = [2005, 2007, 2013, 2017, 2018]

# === Download missing tickers ===
NEW_TICKERS = ['^MERV', 'ARSUSD=X', '^KS11', 'KRWUSD=X']

def fetch_yf(ticker, timeout=45):
    fp = RAW_M / f'{ticker.replace("^","_").replace("=","_").replace(".","_")}.parquet'
    if fp.exists():
        return pd.read_parquet(fp)
    try:
        import yfinance as yf
        print(f'  downloading {ticker}...', flush=True)
        t0 = time.time()
        df = yf.download(ticker, start='1990-01-01', end='2024-12-31', progress=False, auto_adjust=True, timeout=timeout)
        if df is None or df.empty:
            print(f'  {ticker}: empty', flush=True); return None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df[['Close']].rename(columns={'Close': ticker}).dropna()
        df.to_parquet(fp)
        print(f'  {ticker}: {len(df)} rows ({time.time()-t0:.1f}s)', flush=True)
        return df
    except Exception as e:
        print(f'  {ticker} failed: {e}', flush=True); return None

print('Fetching new tickers...', flush=True)
for tk in NEW_TICKERS:
    fetch_yf(tk)

# Load all cached
data = {pd.read_parquet(fp).columns[0]: pd.read_parquet(fp) for fp in RAW_M.glob('*.parquet')}
print(f'\ntotal cached tickers: {len(data)}', flush=True)
for tk in NEW_TICKERS:
    if tk in data:
        print(f'  ✓ {tk}: {data[tk].index.min().date()} - {data[tk].index.max().date()}')
    else:
        print(f'  ✗ {tk} NOT AVAILABLE')

# === Market features ===
def window_signals(ticker, ref_date, years=2):
    if ticker not in data: return {}
    df = data[ticker]
    end = pd.Timestamp(ref_date) - pd.Timedelta(days=1)
    start = end - pd.Timedelta(days=int(365.25 * years))
    s = df.loc[start:end, ticker].dropna()
    if len(s) < 60: return {}
    logp = np.log(s); r = logp.diff().dropna()
    cummax = s.cummax(); dd = (s/cummax-1).min()
    ty = (logp.index - logp.index[0]).days.values / 365.25
    slope = np.polyfit(ty, logp.values, 1)[0] if len(ty) > 5 else np.nan
    half = len(r) // 2
    vol_f = r.iloc[:half].std()*np.sqrt(252); vol_l = r.iloc[half:].std()*np.sqrt(252)
    return {'ret_total':float(logp.iloc[-1]-logp.iloc[0]),'vol_realized':float(r.std()*np.sqrt(252)),
            'max_drawdown':float(dd),'trend_slope':float(slope),
            'vol_ratio':float(vol_l/vol_f) if vol_f>0 else np.nan}

def case_row(label, equity, fx, etf, ref_date, iso3):
    row = {'label':label,'ref_date':ref_date,'iso3':iso3,'ref_year':pd.Timestamp(ref_date).year}
    for key,tk in [('eq',equity),('etf',etf),('fx',fx),('oil','CL=F'),('gold','GC=F'),('emb','EMB'),('vix','^VIX')]:
        for k,v in (window_signals(tk, ref_date) if tk else {}).items():
            row[f'{key}_{k}'] = v
    return row

pos = [case_row(c[0],c[3],c[4],c[5],c[2],c[6]) for c in CASES]
df_pos = pd.DataFrame(pos); df_pos['is_collapse'] = 1
neg = []
for name,eq,fx,_,iso3 in CONTROLS:
    for yr in CONTROL_REF_YEARS:
        neg.append(case_row(f'{name}_{yr}', eq, fx, None, f'{yr}-06-30', iso3))
df_neg = pd.DataFrame(neg); df_neg['is_collapse'] = 0
df_all = pd.concat([df_pos, df_neg], ignore_index=True)
print(f'\nmarket features: {df_all.shape}, n_pos={df_pos.shape[0]}, n_neg={df_neg.shape[0]}', flush=True)

# === Merge state_panel_debt ===
panel = pd.read_csv(PROC / 'state_panel_debt.csv')
DEBT_COLS = ['gov_debt','ext_debt','debt_service','interest_revenue','curr_account','npl','priv_credit']
STATE_COLS = ['A','eps','H','kappa','gamma']

def window_stats(iso3, ref_year, years=2):
    sub = panel[(panel.iso3 == iso3) & (panel.year.between(ref_year-years, ref_year-1))]
    if sub.empty: return {}
    out = {}
    for c in STATE_COLS:
        out[f'st_mean_{c}'] = sub[c].mean()
        if sub[c].notna().sum() >= 2:
            y = sub[c].dropna(); t = (y.index.values - y.index.values.min()).astype(float)
            try: out[f'st_slope_{c}'] = np.polyfit(t, y.values, 1)[0]
            except Exception: out[f'st_slope_{c}'] = np.nan
            out[f'st_std_{c}'] = y.std()
        else:
            out[f'st_slope_{c}'] = np.nan; out[f'st_std_{c}'] = np.nan
    for c in DEBT_COLS:
        out[f'd_mean_{c}']  = sub[c].mean()
        if sub[c].notna().sum() >= 2:
            y = sub[c].dropna(); t = (y.index.values - y.index.values.min()).astype(float)
            try: out[f'd_slope_{c}'] = np.polyfit(t, y.values, 1)[0]
            except Exception: out[f'd_slope_{c}'] = np.nan
        else:
            out[f'd_slope_{c}'] = np.nan
    d = sub['eps']*(1-sub['H']) - sub['kappa']*(1-sub['gamma'])
    out['drive_mean'] = d.mean()
    if d.notna().sum() >= 2:
        yv = d.dropna(); t = (yv.index.values - yv.index.values.min()).astype(float)
        try: out['drive_slope'] = np.polyfit(t, yv.values, 1)[0]
        except Exception: out['drive_slope'] = np.nan
    else:
        out['drive_slope'] = np.nan
    return out

ext_rows = [window_stats(r.iso3, r.ref_year) for r in df_all.itertuples()]
df_all2 = pd.concat([df_all.reset_index(drop=True), pd.DataFrame(ext_rows).reset_index(drop=True)], axis=1)
df_all2.to_csv(OUT / 'wave1_features.csv', index=False)

# Coverage report — NEW historical cases
print('\n=== Coverage on Wave-1 new cases ===')
new_cases = ['MEX_1994','THA_1997','IDN_1998','KOR_1997','ARG_2001']
for label in new_cases:
    row = df_all2[df_all2.label == label].iloc[0]
    eq_ok = pd.notna(row.get('eq_ret_total', np.nan))
    fx_ok = pd.notna(row.get('fx_ret_total', np.nan))
    drv_ok = pd.notna(row.get('drive_mean', np.nan))
    A_ok   = pd.notna(row.get('st_mean_A', np.nan))
    print(f'  {label}: eq={"Y" if eq_ok else "N"} fx={"Y" if fx_ok else "N"} drive={"Y" if drv_ok else "N"} A={"Y" if A_ok else "N"}')

# === LOCO 4-way ablation on extended panel ===
def run_loco(df_in, feat_cols, miss_threshold=0.70):
    X = df_in[feat_cols].values.astype(float); y = df_in['is_collapse'].values
    pos_idx = np.where(y==1)[0]; neg_idx = np.where(y==0)[0]
    miss = np.isnan(X[y==1]).mean(axis=0); keep = miss < miss_threshold
    X = X[:, keep]
    if X.shape[1] == 0:
        return {'features':0,'AUC':np.nan,'CI_lo':np.nan,'CI_hi':np.nan,'perm_p':np.nan,'oof':np.full(len(df_in),np.nan)}
    oof = np.full(len(df_in), np.nan)
    for ho in pos_idx:
        tm = np.ones(len(df_in),dtype=bool); tm[ho]=False
        Xtr,ytr = X[tm],y[tm]; Xte = X[~tm]
        med = np.nanmedian(Xtr, axis=0)
        Xtr = np.where(np.isnan(Xtr),med,Xtr); Xte = np.where(np.isnan(Xte),med,Xte)
        sc = StandardScaler().fit(Xtr)
        clf = LogisticRegression(C=1.0, max_iter=2000, class_weight='balanced').fit(sc.transform(Xtr), ytr)
        oof[ho] = clf.predict_proba(sc.transform(Xte))[:,1][0]
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    for _, te in kf.split(neg_idx):
        tm = np.ones(len(df_in),dtype=bool); tm[neg_idx[te]]=False
        Xtr,ytr = X[tm],y[tm]; Xte = X[neg_idx[te]]
        med = np.nanmedian(Xtr, axis=0)
        Xtr = np.where(np.isnan(Xtr),med,Xtr); Xte = np.where(np.isnan(Xte),med,Xte)
        sc = StandardScaler().fit(Xtr)
        clf = LogisticRegression(C=1.0, max_iter=2000, class_weight='balanced').fit(sc.transform(Xtr), ytr)
        oof[neg_idx[te]] = clf.predict_proba(sc.transform(Xte))[:,1]
    m = ~np.isnan(oof); auc = roc_auc_score(y[m], oof[m])
    rng = np.random.default_rng(7)
    boots = []
    for _ in range(2000):
        idx = rng.integers(0, m.sum(), m.sum())
        yv,pv = y[m][idx], oof[m][idx]
        if len(np.unique(yv))<2: continue
        boots.append(roc_auc_score(yv,pv))
    lo,hi = np.percentile(boots, [2.5,97.5])
    perms = [roc_auc_score(rng.permutation(y[m]), oof[m]) for _ in range(2000)]
    p = (np.array(perms) >= auc).mean()
    return {'features':int(keep.sum()),'AUC':auc,'CI_lo':lo,'CI_hi':hi,'perm_p':p,'oof':oof}

market_cols  = [c for c in df_all2.columns if any(c.startswith(p) for p in ('eq_','etf_','fx_','oil_','gold_','emb_','vix_')) and not c.endswith('_n_obs')]
struct_cols  = [c for c in df_all2.columns if c.startswith('st_mean_') or c == 'drive_mean']
debt_cols    = [c for c in df_all2.columns if c.startswith('d_mean_')]
traj_cols    = [c for c in df_all2.columns if c.startswith('st_slope_') or c.startswith('st_std_') or c == 'drive_slope' or c.startswith('d_slope_')]

print(f'\nfeatures: market={len(market_cols)} struct={len(struct_cols)} debt={len(debt_cols)} traj={len(traj_cols)}', flush=True)

print('\n=== LOCO 4-way ablation (n_pos=17) ===', flush=True)
r_mkt = run_loco(df_all2, market_cols)
r_ms  = run_loco(df_all2, market_cols + struct_cols)
r_msd = run_loco(df_all2, market_cols + struct_cols + debt_cols)
r_all = run_loco(df_all2, market_cols + struct_cols + debt_cols + traj_cols)

summary = pd.DataFrame([
    {'model':'market-only',                  **{k:v for k,v in r_mkt.items() if k != 'oof'}},
    {'model':'market+structural',            **{k:v for k,v in r_ms.items()  if k != 'oof'}},
    {'model':'market+structural+debt',       **{k:v for k,v in r_msd.items() if k != 'oof'}},
    {'model':'market+structural+debt+traj',  **{k:v for k,v in r_all.items() if k != 'oof'}},
])
print(summary.to_string(index=False))
summary.to_csv(OUT / 'wave1_loco_summary.csv', index=False)

per = pd.DataFrame({
    'label': df_all2['label'], 'is_collapse': df_all2['is_collapse'],
    'oof_market': r_mkt['oof'], 'oof_ms': r_ms['oof'],
    'oof_msd': r_msd['oof'], 'oof_msdt': r_all['oof'],
})
per.to_csv(OUT / 'wave1_loco_predictions.csv', index=False)
print('\n=== COLLAPSE CASES (sorted by full model) ===')
print(per[per.is_collapse==1].sort_values('oof_msdt', ascending=False).to_string(index=False))
