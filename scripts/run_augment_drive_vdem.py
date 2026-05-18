"""Wave 2: augment collapse_warning_signals.csv with V-Dem indicators (gamma proxy pre-1996).

Adds vdem_corr (corruption), vdem_libdem (lib-democracy), p_polity2 (Polity).
Where original gamma (WGI-based) is NaN but vdem_corr is present, fills it.
Recomputes drive D = eps*(1-H) - kappa*(1-gamma) wherever inputs allow.
"""
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
OUT  = ROOT / 'output'
RAW  = ROOT / 'data' / 'raw'

# === Load QoG ===
qog_cols = ['ccodealp','year','vdem_corr','vdem_libdem','vdem_polyarchy','p_polity2']
qog = pd.read_csv(RAW / 'qog' / 'qog_bas_ts.csv', usecols=qog_cols, low_memory=False)
qog = qog.rename(columns={'ccodealp':'iso3'})
print(f'QoG rows: {len(qog)}; vdem_corr coverage: {qog.vdem_corr.notna().sum()}', flush=True)

# === Load existing collapse_warning_signals ===
drv = pd.read_csv(OUT / 'collapse_warning_signals.csv')
drv['country'] = drv['country'].str.strip().str.strip('"')
drv['iso3']    = drv['iso3'].str.strip().str.strip('"')
print(f'warning_signals rows: {len(drv)}, drive non-null: {drv.drive.notna().sum()}', flush=True)
print(f'gamma non-null: {drv.gamma.notna().sum()}, kappa non-null: {drv.kappa.notna().sum()}', flush=True)

# === Merge V-Dem ===
ext = drv.merge(qog, on=['iso3','year'], how='left')
print(f'\npost-merge vdem_corr coverage: {ext.vdem_corr.notna().sum()}/{len(ext)}', flush=True)
# Per-case coverage
print('\nVDEM corr coverage per case:')
print(ext.groupby('case').vdem_corr.apply(lambda s: f'{s.notna().sum()}/{len(s)}').to_string())

# === Fill gamma where missing ===
# Original: gamma = 1 - (WGI_estimate + 2.5)/5 (lower WGI -> higher gamma).
# V-Dem corruption: higher = more corrupt -> conceptually same direction as gamma.
# Both are in [0,1] after normalization.
ext['gamma_orig'] = ext['gamma']
ext['gamma_filled'] = ext['gamma'].fillna(ext['vdem_corr'])
filled_n = (ext['gamma'].isna() & ext['vdem_corr'].notna()).sum()
print(f'\ngamma filled with vdem_corr: {filled_n} rows', flush=True)
print(f'gamma_filled coverage: {ext.gamma_filled.notna().sum()}/{len(ext)}')

# === Recompute drive ===
ext['drive_orig']   = ext['drive']
ext['drive_filled'] = ext['eps'] * (1 - ext['H']) - ext['kappa'] * (1 - ext['gamma_filled'])
print(f'drive recomputed: {ext.drive_filled.notna().sum()}/{len(ext)} rows', flush=True)
print(f'  was: {ext.drive_orig.notna().sum()}/{len(ext)}')

# Per-case drive coverage after fill
print('\ndrive_filled coverage per case:')
print(ext.groupby('case').drive_filled.apply(lambda s: f'{s.notna().sum()}/{len(s)}').to_string())

ext.to_csv(OUT / 'collapse_warning_signals_extended.csv', index=False)
print(f'\nsaved -> collapse_warning_signals_extended.csv', flush=True)

# === Re-run §11.2 combined LOCO with extended structural features ===
# Need to rebuild market df_all from cached parquets
RAW_M = ROOT / 'data' / 'raw' / 'markets'
data = {pd.read_parquet(fp).columns[0]: pd.read_parquet(fp) for fp in RAW_M.glob('*.parquet')}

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
    ('THA_2014','Thailand', '2014-05-22','^SET.BK','THBUSD=X','EEM','THA'),
    ('TUR_2016','Turkey',   '2016-07-15','XU100.IS','TRYUSD=X','EEM','TUR'),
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
    return {'ret_total':float(logp.iloc[-1]-logp.iloc[0]), 'vol_realized':float(r.std()*np.sqrt(252)),
            'max_drawdown':float(dd), 'trend_slope':float(slope),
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

# Aggregate extended structural per (iso3, ref_year)
def mean_struct(iso3, ref_year):
    sub = ext[(ext.iso3 == iso3) & (ext.year.between(ref_year-2, ref_year-1))]
    return {
        'drive_orig_mean':   sub['drive_orig'].mean()   if not sub.empty else np.nan,
        'drive_filled_mean': sub['drive_filled'].mean() if not sub.empty else np.nan,
        'A_mean':            sub['A'].mean(),
        'eps_mean':          sub['eps'].mean(),
        'H_mean':            sub['H'].mean(),
        'kappa_mean':        sub['kappa'].mean(),
        'gamma_filled_mean': sub['gamma_filled'].mean(),
        'vdem_corr_mean':    sub['vdem_corr'].mean(),
        'vdem_libdem_mean':  sub['vdem_libdem'].mean(),
        'polity_mean':       sub['p_polity2'].mean(),
    }

struct = pd.DataFrame([mean_struct(r.iso3, r.ref_year) for r in df_all.itertuples()])
df_all2 = pd.concat([df_all.reset_index(drop=True), struct.reset_index(drop=True)], axis=1)
df_all2.to_csv(OUT / 'market_struct_extended_features.csv', index=False)

# Coverage
print('\nExtended struct coverage on collapse cases:')
for col in ['drive_orig_mean','drive_filled_mean','vdem_corr_mean','vdem_libdem_mean','polity_mean']:
    n = df_all2[df_all2.is_collapse==1][col].notna().sum()
    print(f'  {col:25s} {n}/12')

def run_loco(df_in, feat_cols):
    X = df_in[feat_cols].values.astype(float); y = df_in['is_collapse'].values
    pos_idx = np.where(y==1)[0]; neg_idx = np.where(y==0)[0]
    miss = np.isnan(X[y==1]).mean(axis=0); keep = miss < 0.70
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
struct_orig  = ['drive_orig_mean','A_mean','eps_mean','H_mean','kappa_mean']
struct_filled = ['drive_filled_mean','A_mean','eps_mean','H_mean','kappa_mean','gamma_filled_mean','vdem_corr_mean','vdem_libdem_mean','polity_mean']

print('\n=== LOCO ablation ===', flush=True)
res_mkt    = run_loco(df_all2, market_cols)
res_orig   = run_loco(df_all2, market_cols + struct_orig)
res_filled = run_loco(df_all2, market_cols + struct_filled)

summary = pd.DataFrame([
    {'model':'market-only',                              **{k:v for k,v in res_mkt.items()    if k!='oof'}},
    {'model':'market+structural(orig)',                  **{k:v for k,v in res_orig.items()   if k!='oof'}},
    {'model':'market+structural(vdem-filled+regime)',    **{k:v for k,v in res_filled.items() if k!='oof'}},
])
print(summary.to_string(index=False))
summary.to_csv(OUT / 'market_struct_extended_loco_summary.csv', index=False)

per = pd.DataFrame({
    'label': df_all2['label'], 'is_collapse': df_all2['is_collapse'],
    'oof_market': res_mkt['oof'],
    'oof_market_struct_orig': res_orig['oof'],
    'oof_market_struct_filled': res_filled['oof'],
    'drive_orig': df_all2['drive_orig_mean'],
    'drive_filled': df_all2['drive_filled_mean'],
    'vdem_corr': df_all2['vdem_corr_mean'],
})
per.to_csv(OUT / 'market_struct_extended_predictions.csv', index=False)
print('\n=== COLLAPSE CASES ===')
print(per[per.is_collapse==1].sort_values('oof_market_struct_filled', ascending=False).to_string(index=False))
