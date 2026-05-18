"""C1: Correlate market signals (notebook 15) with structural drive D (notebook 09).

Goal: if market signals and drive D are orthogonal (low |r|), combining them should beat either alone.
If redundant (high |r|), they measure the same phenomenon and combination adds nothing.
"""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
RAW  = ROOT / 'data' / 'raw' / 'markets'
OUT  = ROOT / 'output'

# Rebuild df_all from cached parquets (no network)
CASES = [
    ('EGY_2011','Egypt',    '2011-01-25','^CASE30','EGPUSD=X','GAF', 'EGY'),
    ('TUN_2011','Tunisia',  '2010-12-17','^TUNINDEX','TNDUSD=X','GAF','TUN'),
    ('LBN_2019','Lebanon',  '2019-10-17',None,'LBPUSD=X','GAF',     'LBN'),
    ('UKR_2014','Ukraine',  '2014-02-22',None,'UAHUSD=X','RSX',     'UKR'),
    ('VEN_2014','Venezuela','2014-02-12',None,None,'ILF',           'VEN'),
    ('RUS_2014','Russia',   '2014-03-01','IMOEX.ME','RUBUSD=X','RSX','RUS'),
    ('IRQ_2003','Iraq',     '2003-03-20',None,None,None,             'IRQ'),
    ('LBY_2011','Libya',    '2011-02-17',None,None,'GAF',           'LBY'),
    ('SYR_2011','Syria',    '2011-03-15',None,None,'GAF',           'SYR'),
    ('YEM_2014','Yemen',    '2014-09-21',None,None,'GAF',           'YEM'),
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

data = {pd.read_parquet(fp).columns[0]: pd.read_parquet(fp) for fp in RAW.glob('*.parquet')}

def window_signals(ticker, ref_date, years=2):
    if ticker not in data: return {}
    df = data[ticker]
    end = pd.Timestamp(ref_date) - pd.Timedelta(days=1)
    start = end - pd.Timedelta(days=int(365.25 * years))
    s = df.loc[start:end, ticker].dropna()
    if len(s) < 60: return {}
    logp = np.log(s); r = logp.diff().dropna()
    cummax = s.cummax(); dd = (s / cummax - 1).min()
    ty = (logp.index - logp.index[0]).days.values / 365.25
    slope = np.polyfit(ty, logp.values, 1)[0] if len(ty) > 5 else np.nan
    half = len(r) // 2
    vol_f = r.iloc[:half].std() * np.sqrt(252)
    vol_l = r.iloc[half:].std() * np.sqrt(252)
    return {'ret_total': float(logp.iloc[-1]-logp.iloc[0]),
            'vol_realized': float(r.std()*np.sqrt(252)),
            'max_drawdown': float(dd), 'trend_slope': float(slope),
            'vol_ratio': float(vol_l/vol_f) if vol_f > 0 else np.nan}

def case_row(label, equity, fx, etf, ref_date, iso3):
    row = {'label': label, 'ref_date': ref_date, 'iso3': iso3, 'ref_year': pd.Timestamp(ref_date).year}
    for key, tk in [('eq',equity),('etf',etf),('fx',fx),('oil','CL=F'),('gold','GC=F'),('emb','EMB'),('vix','^VIX')]:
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
print(f'market features: {df_all.shape}', flush=True)

# Load drive D
drv = pd.read_csv(OUT / 'collapse_warning_signals.csv')
# Strip whitespace and quotes from country names (CSV had some quoted entries)
drv['country'] = drv['country'].str.strip().str.strip('"')
# Aggregate drive over the pre-window (ref_year-2, ref_year-1) per (iso3, ref_year)
def mean_drive(iso3, ref_year):
    sub = drv[(drv.iso3 == iso3) & (drv.year.between(ref_year-2, ref_year-1))]
    if sub.empty: return {'drive_mean':np.nan,'A_mean':np.nan,'eps_mean':np.nan,'H_mean':np.nan,
                         'kappa_mean':np.nan,'gamma_mean':np.nan,'H_margin_mean':np.nan,
                         'drive_n':0}
    return {
        'drive_mean': sub['drive'].mean(),
        'A_mean': sub['A'].mean(), 'eps_mean': sub['eps'].mean(), 'H_mean': sub['H'].mean(),
        'kappa_mean': sub['kappa'].mean(), 'gamma_mean': sub['gamma'].mean(),
        'H_margin_mean': sub['H_margin'].mean(),
        'drive_n': int(sub.dropna(subset=['drive']).shape[0]),
    }

drive_rows = [mean_drive(r.iso3, r.ref_year) for r in df_all.itertuples()]
drive_df = pd.DataFrame(drive_rows)
df_all2 = pd.concat([df_all.reset_index(drop=True), drive_df.reset_index(drop=True)], axis=1)
print(f'drive coverage: {df_all2.drive_mean.notna().sum()}/{len(df_all2)} rows', flush=True)
print(f'  on collapses: {df_all2[df_all2.is_collapse==1].drive_mean.notna().sum()}/12')
print(f'  on controls : {df_all2[df_all2.is_collapse==0].drive_mean.notna().sum()}/60')

# === Correlation analysis ===
market_cols = [c for c in df_all2.columns
               if any(c.startswith(p) for p in ('eq_','etf_','fx_','oil_','gold_','emb_','vix_'))
               and not c.endswith('_n_obs')]
struct_cols = ['drive_mean','A_mean','eps_mean','H_mean','kappa_mean','gamma_mean','H_margin_mean']

print('\n=== Pearson r (market signal vs structural) ===')
corr_rows = []
for s in struct_cols:
    if df_all2[s].notna().sum() < 5: continue
    for m in market_cols:
        sub = df_all2[[s,m]].dropna()
        if len(sub) < 5: continue
        r,_ = pearsonr(sub[s], sub[m]); rs,_ = spearmanr(sub[s], sub[m])
        corr_rows.append({'structural':s, 'market':m, 'pearson_r':r, 'spearman_r':rs, 'n':len(sub)})
corr_df = pd.DataFrame(corr_rows)
corr_df.to_csv(OUT / 'market_vs_drive_correlation.csv', index=False)

# Most correlated pairs
print('\nTop 15 |Pearson r| pairs:')
print(corr_df.reindex(corr_df['pearson_r'].abs().sort_values(ascending=False).index).head(15).to_string(index=False))
print('\nMedian |r| by structural variable:')
print(corr_df.assign(abs_r=corr_df.pearson_r.abs()).groupby('structural').abs_r.median().sort_values(ascending=False))

# === LOCO-CV: structural only, market only, combined ===
def run_loco(df_in, feat_cols):
    X = df_in[feat_cols].values.astype(float)
    y = df_in['is_collapse'].values
    pos_idx = np.where(y==1)[0]; neg_idx = np.where(y==0)[0]
    miss = np.isnan(X[y==1]).mean(axis=0); keep = miss < 0.70
    X = X[:, keep]
    if X.shape[1] == 0: return {'features':0,'AUC':np.nan,'CI_lo':np.nan,'CI_hi':np.nan,'perm_p':np.nan,'oof':np.full(len(df_in),np.nan)}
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
    m = ~np.isnan(oof)
    auc = roc_auc_score(y[m], oof[m])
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

print('\n=== LOCO-CV ablation ===')
res_mkt    = run_loco(df_all2, market_cols)
res_struct = run_loco(df_all2, struct_cols)
res_comb   = run_loco(df_all2, market_cols + struct_cols)

summary = pd.DataFrame([
    {'model':'structural-only',     **{k:v for k,v in res_struct.items() if k!='oof'}},
    {'model':'market-only',         **{k:v for k,v in res_mkt.items()    if k!='oof'}},
    {'model':'market+structural',   **{k:v for k,v in res_comb.items()   if k!='oof'}},
])
print(summary.to_string(index=False))
summary.to_csv(OUT / 'market_struct_combined_loco_summary.csv', index=False)

per = pd.DataFrame({
    'label': df_all2['label'], 'is_collapse': df_all2['is_collapse'],
    'oof_struct': res_struct['oof'], 'oof_market': res_mkt['oof'], 'oof_combined': res_comb['oof'],
    'drive_mean': df_all2['drive_mean'], 'drive_n': df_all2['drive_n'],
})
per.to_csv(OUT / 'market_struct_combined_predictions.csv', index=False)
print('\n=== COLLAPSE CASES ===')
print(per[per.is_collapse==1].sort_values('oof_combined', ascending=False).to_string(index=False))
