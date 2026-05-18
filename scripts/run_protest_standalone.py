"""Standalone runner: rebuild market features from cached parquets, add GDELT protest signals, run LOCO-CV.

Skips yfinance entirely (uses cached parquets only). GDELT calls have hard 20s per-request timeout.
"""
import os, sys, time, json
from pathlib import Path
from urllib.parse import quote
import numpy as np, pandas as pd, requests
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
RAW  = ROOT / 'data' / 'raw' / 'markets'
GDELT_CACHE = ROOT / 'data' / 'raw' / 'gdelt'
OUT  = ROOT / 'output'
GDELT_CACHE.mkdir(parents=True, exist_ok=True)

CASES = [
    ('EGY_2011','Egypt',    '2011-01-25','^CASE30','EGPUSD=X','GAF'),
    ('TUN_2011','Tunisia',  '2010-12-17','^TUNINDEX','TNDUSD=X','GAF'),
    ('LBN_2019','Lebanon',  '2019-10-17',None,'LBPUSD=X','GAF'),
    ('UKR_2014','Ukraine',  '2014-02-22',None,'UAHUSD=X','RSX'),
    ('VEN_2014','Venezuela','2014-02-12',None,None,'ILF'),
    ('RUS_2014','Russia',   '2014-03-01','IMOEX.ME','RUBUSD=X','RSX'),
    ('IRQ_2003','Iraq',     '2003-03-20',None,None,None),
    ('LBY_2011','Libya',    '2011-02-17',None,None,'GAF'),
    ('SYR_2011','Syria',    '2011-03-15',None,None,'GAF'),
    ('YEM_2014','Yemen',    '2014-09-21',None,None,'GAF'),
    ('THA_2014','Thailand-coup',     '2014-05-22','^SET.BK','THBUSD=X','EEM'),
    ('TUR_2016','Turkey-coup-attempt','2016-07-15','XU100.IS','TRYUSD=X','EEM'),
]
CONTROLS = [
    ('USA','^GSPC',None,None),('UK','^FTSE','GBPUSD=X',None),
    ('Germany','^GDAXI','EURUSD=X',None),('Japan','^N225','JPYUSD=X',None),
    ('Australia','^AXJO','AUDUSD=X',None),('SaudiAr','^TASI.SR',None,None),
    ('Malaysia','^KLSE','MYRUSD=X',None),('Indonesia','^JKSE','IDRUSD=X',None),
    ('Brazil','^BVSP','BRLUSD=X',None),('Mexico','^MXX','MXNUSD=X',None),
    ('SouthAfrica','^J203.JO','ZARUSD=X',None),('India','^BSESN','INRUSD=X',None),
]
CONTROL_REF_YEARS = [2005, 2007, 2013, 2017, 2018]

# --- Load cached market parquets only (no network) ---
data = {}
for fp in sorted(RAW.glob('*.parquet')):
    df = pd.read_parquet(fp)
    tk = df.columns[0]
    data[tk] = df
print(f'loaded {len(data)} cached tickers', flush=True)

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
    return {
        'ret_total': float(logp.iloc[-1] - logp.iloc[0]),
        'vol_realized': float(r.std() * np.sqrt(252)),
        'max_drawdown': float(dd),
        'trend_slope': float(slope),
        'vol_ratio': float(vol_l / vol_f) if vol_f > 0 else np.nan,
    }

def case_row(label, equity, fx, etf, ref_date):
    row = {'label': label, 'ref_date': ref_date}
    for key, tk in [('eq', equity), ('etf', etf), ('fx', fx),
                    ('oil', 'CL=F'), ('gold', 'GC=F'), ('emb', 'EMB'), ('vix', '^VIX')]:
        for k, v in (window_signals(tk, ref_date) if tk else {}).items():
            row[f'{key}_{k}'] = v
    return row

rows_pos = [case_row(c[0], c[3], c[4], c[5], c[2]) for c in CASES]
df_pos = pd.DataFrame(rows_pos); df_pos['is_collapse'] = 1
rows_neg = []
for name, eq, fx, _ in CONTROLS:
    for yr in CONTROL_REF_YEARS:
        rows_neg.append(case_row(f'{name}_{yr}', eq, fx, None, f'{yr}-06-30'))
df_neg = pd.DataFrame(rows_neg); df_neg['is_collapse'] = 0
df_all = pd.concat([df_pos, df_neg], ignore_index=True)
print(f'market features built: {df_all.shape}', flush=True)

# --- GDELT protest signals ---
FIPS = {
    'Egypt':'EG','Tunisia':'TS','Lebanon':'LE','Ukraine':'UP','Venezuela':'VE',
    'Russia':'RS','Iraq':'IZ','Libya':'LY','Syria':'SY','Yemen':'YM',
    'Thailand-coup':'TH','Turkey-coup-attempt':'TU',
    'USA':'US','UK':'UK','Germany':'GM','Japan':'JA','Australia':'AS',
    'SaudiAr':'SA','Malaysia':'MY','Indonesia':'ID','Brazil':'BR','Mexico':'MX',
    'SouthAfrica':'SF','India':'IN',
}

_LAST_GDELT = [0.0]
GDELT_MIN_INTERVAL = 6.0  # GDELT requires >= 5s between requests

def gdelt_volume(fips, start_dt, end_dt):
    key = f'{fips}_{start_dt.strftime("%Y%m%d")}_{end_dt.strftime("%Y%m%d")}'
    fp = GDELT_CACHE / f'{key}.parquet'
    if fp.exists():
        df = pd.read_parquet(fp)
        if not df.empty: return df  # skip cache if empty (likely 429 from prior run)
    q = quote(f'theme:PROTEST sourcecountry:{fips}')
    url = (f'https://api.gdeltproject.org/api/v2/doc/doc?query={q}'
           f'&mode=timelinevolraw'
           f'&startdatetime={start_dt.strftime("%Y%m%d")}000000'
           f'&enddatetime={end_dt.strftime("%Y%m%d")}235959&format=json')
    for attempt in range(5):
        # global rate limit
        wait = GDELT_MIN_INTERVAL - (time.time() - _LAST_GDELT[0])
        if wait > 0: time.sleep(wait)
        try:
            r = requests.get(url, timeout=30)
            _LAST_GDELT[0] = time.time()
            if r.status_code == 429:
                print(f'    {fips} 429, backoff...', flush=True)
                time.sleep(8 + 4 * attempt); continue
            r.raise_for_status()
            try: js = r.json()
            except json.JSONDecodeError:
                print(f'    {fips} non-JSON', flush=True); time.sleep(3); continue
            tl = js.get('timeline', [])
            if not tl or not tl[0].get('data'):
                df = pd.DataFrame(columns=['date','count'])
            else:
                df = pd.DataFrame(tl[0]['data'])
                df['date'] = pd.to_datetime(df['date'].str[:8], format='%Y%m%d')
                df = df[['date','value']].rename(columns={'value':'count'})
            df.to_parquet(fp); return df
        except Exception as e:
            _LAST_GDELT[0] = time.time()
            print(f'    {fips} err: {e}', flush=True); time.sleep(5)
    df = pd.DataFrame(columns=['date','count']); df.to_parquet(fp); return df

def protest_signals(country, ref_date, years=2):
    fips = FIPS.get(country)
    if not fips: return {}
    end = pd.Timestamp(ref_date) - pd.Timedelta(days=1)
    start = end - pd.Timedelta(days=int(365.25 * years))
    if end < pd.Timestamp('2017-01-01'): return {}
    start = max(start, pd.Timestamp('2017-01-01'))
    df = gdelt_volume(fips, start, end)
    if df.empty or len(df) < 30: return {}
    df = df.set_index('date').sort_index()
    m = df['count'].resample('ME').sum()
    if len(m) < 4: return {}
    t = np.arange(len(m))
    slope = np.polyfit(t, m.values, 1)[0] if m.std() > 0 else 0.0
    half = max(1, len(m) // 2)
    first = m.iloc[:half].mean(); last = m.iloc[-half:].mean()
    ratio = (last / first) if first > 0 else np.nan
    return {
        'prot_total': float(m.sum()), 'prot_slope': float(slope),
        'prot_ratio_last_first': float(ratio) if np.isfinite(ratio) else np.nan,
        'prot_peak': float(m.max()),
    }

print('fetching GDELT...', flush=True)
prot = {}
for label, country, ref, *_ in CASES:
    sigs = protest_signals(country, ref)
    prot[label] = sigs
    print(f'  {label:12s} -> {len(sigs)}', flush=True)
for name, *_ in CONTROLS:
    for yr in CONTROL_REF_YEARS:
        prot[f'{name}_{yr}'] = protest_signals(name, f'{yr}-06-30')
        print(f'  {name}_{yr} -> {len(prot[f"{name}_{yr}"])}', flush=True)

prot_df = pd.DataFrame.from_dict(prot, orient='index').reset_index().rename(columns={'index':'label'})
df_all2 = df_all.merge(prot_df, on='label', how='left')
df_all2.to_csv(OUT / 'market_plus_protest_features.csv', index=False)
print(f'rows with protest: {df_all2["prot_total"].notna().sum() if "prot_total" in df_all2.columns else 0}/{len(df_all2)}', flush=True)

# --- LOCO-CV ---
def run_loco(df_in, feat_cols):
    X_full = df_in[feat_cols].values.astype(float)
    y_full = df_in['is_collapse'].values
    pos_idx = np.where(y_full == 1)[0]; neg_idx = np.where(y_full == 0)[0]
    miss = np.isnan(X_full[y_full == 1]).mean(axis=0)
    keep = miss < 0.70
    X = X_full[:, keep]
    oof = np.full(len(df_in), np.nan)
    for ho in pos_idx:
        tm = np.ones(len(df_in), dtype=bool); tm[ho] = False
        Xtr, ytr = X[tm], y_full[tm]; Xte = X[~tm]
        med = np.nanmedian(Xtr, axis=0)
        Xtr = np.where(np.isnan(Xtr), med, Xtr)
        Xte = np.where(np.isnan(Xte), med, Xte)
        sc = StandardScaler().fit(Xtr)
        clf = LogisticRegression(C=1.0, max_iter=2000, class_weight='balanced')
        clf.fit(sc.transform(Xtr), ytr)
        oof[ho] = clf.predict_proba(sc.transform(Xte))[:,1][0]
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    for _, te in kf.split(neg_idx):
        tm = np.ones(len(df_in), dtype=bool); tm[neg_idx[te]] = False
        Xtr, ytr = X[tm], y_full[tm]; Xte = X[neg_idx[te]]
        med = np.nanmedian(Xtr, axis=0)
        Xtr = np.where(np.isnan(Xtr), med, Xtr)
        Xte = np.where(np.isnan(Xte), med, Xte)
        sc = StandardScaler().fit(Xtr)
        clf = LogisticRegression(C=1.0, max_iter=2000, class_weight='balanced')
        clf.fit(sc.transform(Xtr), ytr)
        oof[neg_idx[te]] = clf.predict_proba(sc.transform(Xte))[:,1]
    m = ~np.isnan(oof)
    auc = roc_auc_score(y_full[m], oof[m])
    rng = np.random.default_rng(7)
    boots = []
    for _ in range(2000):
        idx = rng.integers(0, m.sum(), m.sum())
        yv, pv = y_full[m][idx], oof[m][idx]
        if len(np.unique(yv)) < 2: continue
        boots.append(roc_auc_score(yv, pv))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    perms = [roc_auc_score(rng.permutation(y_full[m]), oof[m]) for _ in range(2000)]
    p = (np.array(perms) >= auc).mean()
    return {'features': int(keep.sum()), 'AUC': auc, 'CI_lo': lo, 'CI_hi': hi, 'perm_p': p, 'oof': oof}

feat_mkt = [c for c in df_all.columns
            if c not in ('label','ref_date','is_collapse') and not c.endswith('_n_obs')]
feat_ext = [c for c in df_all2.columns
            if c not in ('label','ref_date','is_collapse') and not c.endswith('_n_obs')]

print('running LOCO market-only...', flush=True)
res_mkt = run_loco(df_all, feat_mkt)
print(f'  AUC={res_mkt["AUC"]:.3f}', flush=True)
print('running LOCO market+protest...', flush=True)
res_ext = run_loco(df_all2, feat_ext)
print(f'  AUC={res_ext["AUC"]:.3f}', flush=True)

summary = pd.DataFrame([
    {'model':'market-only',    **{k:v for k,v in res_mkt.items() if k != 'oof'}},
    {'model':'market+protest', **{k:v for k,v in res_ext.items() if k != 'oof'}},
])
print('\n=== SUMMARY ===')
print(summary.to_string(index=False))
summary.to_csv(OUT / 'market_vs_marketprotest_loco_summary.csv', index=False)

per = pd.DataFrame({
    'label': df_all2['label'], 'is_collapse': df_all2['is_collapse'],
    'oof_market_only': res_mkt['oof'], 'oof_market_protest': res_ext['oof'],
})
per.to_csv(OUT / 'market_vs_marketprotest_loco_predictions.csv', index=False)
print('\n=== COLLAPSE CASES (sorted by extended) ===')
print(per[per.is_collapse==1].sort_values('oof_market_protest', ascending=False).to_string(index=False))
