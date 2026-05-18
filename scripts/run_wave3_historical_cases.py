"""Wave 3: rozšírenie collapse case set o 9 historických/regionálnych prípadov.

Pridáva ku Wave 1 (n_pos=17) nasledovných kandidátov:

  Tier A (full feature set: market + structural + debt):
    - EGY_2013 — Egypt, Sisi coup (post-Arab-Spring druhá vlna)
    - SDN_2019 — Sudan revolution / al-Bashir
    - MMR_2021 — Myanmar coup
    - ZWE_2008 — Zimbabwe hyperinflation
    - AFG_2021 — Afghanistan Taliban takeover

  Tier B (structural+debt only; pre-yfinance era → market=NaN):
    - USSR_1991 — via RUS proxy
    - YUG_1991 — via HRV + SVN (Yugoslavia breakup)
    - CSK_1993 — via CZE + SVK (Czechoslovakia split)
    - IRN_1979 — Iran revolution
    - SDN_1989 — Sudan al-Bashir coup

Vylúčené po audite pokrytia:
    - LBN_1975 (A: 0/10, kappa: 0/10)
    - VNM_1975 (eps: 0/10, A: 1/10)
    - CSK_1968 (príliš veľa dier; navyše režim sa neskolaboval, upevnil)

Audit pokrytia v 10y okne pred ref_year (state_panel_debt + V-Dem fill):
                       A    eps  H    kappa gamma_filled gov_debt curr_acc priv_cr
  Wave 3 Tier A (5 case, prevažne full)
  Wave 3 Tier B (5 case, structural len)
  USSR/YUG/CSK/IRN: γ_orig 0/10 → γ_filled cez QoG V-Dem corruption.

Output:
  - output/wave3_features.csv          — features per case
  - output/wave3_coverage.csv          — per-case coverage report (which vrstvy)
  - output/wave3_loco_summary.csv      — LOCO ablácia (full + per-type)
  - output/wave3_loco_predictions.csv  — per-case OOF predikcie

Poznámka k interpretácii: rozšírená vzorka pridáva nové **typy** kolapsu (peaceful
separation, revolution, hyperinflation, foreign intervention). LOCO AUC sa môže
zhoršiť, pretože model bol trénovaný prevažne na Arab-Spring + currency krízach.
Per-type stratifikácia ukáže, či model zovšeobecňuje, alebo zlyháva na nových
typoch.
"""
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
RAW_M = ROOT / 'data' / 'raw' / 'markets'
RAW_M_TMP = ROOT / 'data' / 'tmp' / 'markets'  # parking location per 2026-05-17
RAW   = ROOT / 'data' / 'raw'
OUT   = ROOT / 'output'
PROC  = ROOT / 'data' / 'processed'

# ============================================================
# CASES — Wave 0 (12) + Wave 1 (5) + Wave 3 (10)
# Schema: (label, country, ref_date, equity, fx, etf, iso3, collapse_type)
# ============================================================
CASES = [
    # Wave 0 — Arab Spring + post-Soviet + Middle East
    ('EGY_2011','Egypt',    '2011-01-25','^CASE30','EGPUSD=X','GAF','EGY','arab_spring'),
    ('TUN_2011','Tunisia',  '2010-12-17','^TUNINDEX','TNDUSD=X','GAF','TUN','arab_spring'),
    ('LBN_2019','Lebanon',  '2019-10-17',None,'LBPUSD=X','GAF','LBN','debt_crisis'),
    ('UKR_2014','Ukraine',  '2014-02-22',None,'UAHUSD=X','RSX','UKR','regime_change'),
    ('VEN_2014','Venezuela','2014-02-12',None,None,'ILF','VEN','authoritarian_drift'),
    ('RUS_2014','Russia',   '2014-03-01','IMOEX.ME','RUBUSD=X','RSX','RUS','authoritarian_drift'),
    ('IRQ_2003','Iraq',     '2003-03-20',None,None,None,'IRQ','foreign_intervention'),
    ('LBY_2011','Libya',    '2011-02-17',None,None,'GAF','LBY','arab_spring'),
    ('SYR_2011','Syria',    '2011-03-15',None,None,'GAF','SYR','arab_spring'),
    ('YEM_2014','Yemen',    '2014-09-21',None,None,'GAF','YEM','civil_war'),
    ('THA_2014','Thailand-coup',     '2014-05-22','^SET.BK','THBUSD=X','EEM','THA','coup'),
    ('TUR_2016','Turkey-coup-attempt','2016-07-15','XU100.IS','TRYUSD=X','EEM','TUR','coup'),
    # Wave 1 — historical EM financial crises
    ('MEX_1994','Mexico-Tequila',   '1994-12-20','^MXX',  'MXNUSD=X','EEM','MEX','currency_crisis'),
    ('THA_1997','Thailand-AsianFC', '1997-07-02','^SET.BK','THBUSD=X','EEM','THA','currency_crisis'),
    ('IDN_1998','Indonesia-Suharto','1998-05-21','^JKSE', 'IDRUSD=X','EEM','IDN','currency_crisis'),
    ('KOR_1997','Korea-IMF',        '1997-11-21','^KS11', 'KRWUSD=X','EEM','KOR','currency_crisis'),
    ('ARG_2001','Argentina-default','2001-12-20','^MERV', 'ARSUSD=X','ILF','ARG','debt_crisis'),
    # === Wave 3 Tier A — post-1995 ekonomické/politické kolapsy s market vrstvou ===
    ('EGY_2013','Egypt-Sisi',       '2013-07-03','^CASE30','EGPUSD=X','GAF','EGY','coup'),
    ('SDN_2019','Sudan-Bashir-fall','2019-04-11',None,'SDGUSD=X','GAF','SDN','revolution'),
    ('MMR_2021','Myanmar-coup',     '2021-02-01',None,'MMKUSD=X','EEM','MMR','coup'),
    ('ZWE_2008','Zimbabwe-hyperinfl','2008-11-01',None,None,'GAF','ZWE','hyperinflation'),
    ('AFG_2021','Afghanistan-Taliban','2021-08-15',None,None,None,'AFG','foreign_intervention'),
    # === Wave 3 Tier B — pre-yfinance: štrukturálne dáta only ===
    ('USSR_1991','USSR-collapse-via-RUS','1991-12-26',None,None,None,'RUS','regime_failure'),
    ('YUG_1991_HRV','Yugoslavia-via-HRV','1991-06-25',None,None,None,'HRV','separation'),
    ('YUG_1991_SVN','Yugoslavia-via-SVN','1991-06-25',None,None,None,'SVN','separation'),
    ('CSK_1993_CZE','Czechoslovakia-via-CZE','1993-01-01',None,None,None,'CZE','separation'),
    ('CSK_1993_SVK','Czechoslovakia-via-SVK','1993-01-01',None,None,None,'SVK','separation'),
    ('IRN_1979','Iran-revolution',  '1979-02-11',None,None,None,'IRN','revolution'),
    ('SDN_1989','Sudan-Bashir-coup','1989-06-30',None,None,None,'SDN','coup'),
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

# ============================================================
# Load market cache (Wave 1 + already cached). No new downloads — Tier A
# missing tickers (Sudan, Myanmar, AFG, ZWE) sa nedotiahnu, market=NaN.
# ============================================================
data = {}
market_dirs = [d for d in (RAW_M, RAW_M_TMP) if d.exists()]
parquet_files = [fp for d in market_dirs for fp in d.glob('*.parquet')]
for fp in parquet_files:
    try:
        df = pd.read_parquet(fp)
        if not df.empty:
            data[df.columns[0]] = df
    except Exception:
        pass
print(f'cached tickers: {len(data)}', flush=True)

# ============================================================
# Load + augment state panel with V-Dem γ_filled
# ============================================================
panel = pd.read_csv(PROC / 'state_panel_debt.csv')
try:
    qog = pd.read_csv(RAW / 'qog' / 'qog_bas_ts.csv',
                      usecols=['ccodealp','year','vdem_corr'], low_memory=False)
    qog = qog.rename(columns={'ccodealp':'iso3'})
    panel = panel.merge(qog, on=['iso3','year'], how='left')
    panel['gamma_filled'] = panel['gamma'].fillna(panel['vdem_corr'])
    fill_n = (panel['gamma'].isna() & panel['vdem_corr'].notna()).sum()
    print(f'γ filled via V-Dem: {fill_n} rows; final coverage '
          f'{panel.gamma_filled.notna().sum()}/{len(panel)}', flush=True)
except FileNotFoundError:
    panel['gamma_filled'] = panel['gamma']
    print('QoG not found; γ_filled = γ (no V-Dem fill)', flush=True)

STATE_COLS = ['A','eps','H','kappa','gamma_filled']
DEBT_COLS  = ['gov_debt','ext_debt','debt_service','interest_revenue','curr_account','npl','priv_credit']

# ============================================================
# Market window features
# ============================================================
def window_signals(ticker, ref_date, years=2):
    if ticker is None or ticker not in data: return {}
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
    return {'ret_total':float(logp.iloc[-1]-logp.iloc[0]),
            'vol_realized':float(r.std()*np.sqrt(252)),
            'max_drawdown':float(dd),'trend_slope':float(slope),
            'vol_ratio':float(vol_l/vol_f) if vol_f > 0 else np.nan}

def case_row(label, equity, fx, etf, ref_date, iso3, ctype=None):
    row = {'label':label,'ref_date':ref_date,'iso3':iso3,
           'ref_year':pd.Timestamp(ref_date).year,'collapse_type':ctype}
    for key,tk in [('eq',equity),('etf',etf),('fx',fx),
                   ('oil','CL=F'),('gold','GC=F'),('emb','EMB'),('vix','^VIX')]:
        for k,v in (window_signals(tk, ref_date) if tk else {}).items():
            row[f'{key}_{k}'] = v
    return row

pos_rows = [case_row(c[0],c[3],c[4],c[5],c[2],c[6],c[7]) for c in CASES]
df_pos = pd.DataFrame(pos_rows); df_pos['is_collapse'] = 1
neg_rows = [case_row(f'{name}_{yr}', eq, fx, None, f'{yr}-06-30', iso3, 'control')
            for name,eq,fx,_,iso3 in CONTROLS for yr in CONTROL_REF_YEARS]
df_neg = pd.DataFrame(neg_rows); df_neg['is_collapse'] = 0
df_all = pd.concat([df_pos, df_neg], ignore_index=True)

print(f'cases: {len(df_pos)} pos + {len(df_neg)} neg = {len(df_all)}', flush=True)

# ============================================================
# Structural + debt window features
# ============================================================
def window_stats(iso3, ref_year, years=2):
    sub = panel[(panel.iso3 == iso3) & panel.year.between(ref_year-years, ref_year-1)]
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
        out[f'd_mean_{c}'] = sub[c].mean()
        if sub[c].notna().sum() >= 2:
            y = sub[c].dropna(); t = (y.index.values - y.index.values.min()).astype(float)
            try: out[f'd_slope_{c}'] = np.polyfit(t, y.values, 1)[0]
            except Exception: out[f'd_slope_{c}'] = np.nan
        else:
            out[f'd_slope_{c}'] = np.nan
    d = sub['eps']*(1-sub['H']) - sub['kappa']*(1-sub['gamma_filled'])
    out['drive_mean'] = d.mean()
    if d.notna().sum() >= 2:
        yv = d.dropna(); t = (yv.index.values - yv.index.values.min()).astype(float)
        try: out['drive_slope'] = np.polyfit(t, yv.values, 1)[0]
        except Exception: out['drive_slope'] = np.nan
    else:
        out['drive_slope'] = np.nan
    return out

ext_rows = [window_stats(r.iso3, r.ref_year) for r in df_all.itertuples()]
df_all2 = pd.concat([df_all.reset_index(drop=True),
                     pd.DataFrame(ext_rows).reset_index(drop=True)], axis=1)
df_all2.to_csv(OUT / 'wave3_features.csv', index=False)
print(f'features saved: {df_all2.shape}', flush=True)

# ============================================================
# Per-case coverage report (which vrstvy sú dostupné)
# ============================================================
def has_vrstva(row, prefix):
    cols = [c for c in df_all2.columns if c.startswith(prefix)]
    return int(any(pd.notna(row.get(c)) for c in cols))

cov = []
for r in df_all2.itertuples():
    cov.append({
        'label': r.label, 'iso3': r.iso3, 'ref_year': r.ref_year,
        'collapse_type': r.collapse_type, 'is_collapse': r.is_collapse,
        'market_eq':   has_vrstva(r._asdict(), 'eq_'),
        'market_fx':   has_vrstva(r._asdict(), 'fx_'),
        'structural':  has_vrstva(r._asdict(), 'st_mean_'),
        'debt':        has_vrstva(r._asdict(), 'd_mean_'),
        'drive':       int(pd.notna(getattr(r, 'drive_mean', np.nan))),
    })
df_cov = pd.DataFrame(cov)
df_cov.to_csv(OUT / 'wave3_coverage.csv', index=False)

print('\n=== POKRYTIE — Wave 3 nové cases ===')
new_labels = [c[0] for c in CASES[17:]]
print(df_cov[df_cov.label.isin(new_labels)].to_string(index=False))

# ============================================================
# LOCO 4-way ablation + per-type stratifikácia
# ============================================================
def run_loco(df_in, feat_cols, miss_threshold=0.70, seed=7):
    X = df_in[feat_cols].values.astype(float); y = df_in['is_collapse'].values
    pos_idx = np.where(y == 1)[0]; neg_idx = np.where(y == 0)[0]
    miss = np.isnan(X[y == 1]).mean(axis=0); keep = miss < miss_threshold
    X = X[:, keep]
    if X.shape[1] == 0:
        return {'features':0,'AUC':np.nan,'CI_lo':np.nan,'CI_hi':np.nan,
                'perm_p':np.nan,'oof':np.full(len(df_in), np.nan)}
    oof = np.full(len(df_in), np.nan)
    for ho in pos_idx:
        tm = np.ones(len(df_in), dtype=bool); tm[ho] = False
        Xtr, ytr = X[tm], y[tm]; Xte = X[~tm]
        med = np.nanmedian(Xtr, axis=0)
        Xtr = np.where(np.isnan(Xtr), med, Xtr); Xte = np.where(np.isnan(Xte), med, Xte)
        sc = StandardScaler().fit(Xtr)
        clf = LogisticRegression(C=1.0, max_iter=2000, class_weight='balanced')\
                .fit(sc.transform(Xtr), ytr)
        oof[ho] = clf.predict_proba(sc.transform(Xte))[:, 1][0]
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    for _, te in kf.split(neg_idx):
        tm = np.ones(len(df_in), dtype=bool); tm[neg_idx[te]] = False
        Xtr, ytr = X[tm], y[tm]; Xte = X[neg_idx[te]]
        med = np.nanmedian(Xtr, axis=0)
        Xtr = np.where(np.isnan(Xtr), med, Xtr); Xte = np.where(np.isnan(Xte), med, Xte)
        sc = StandardScaler().fit(Xtr)
        clf = LogisticRegression(C=1.0, max_iter=2000, class_weight='balanced')\
                .fit(sc.transform(Xtr), ytr)
        oof[neg_idx[te]] = clf.predict_proba(sc.transform(Xte))[:, 1]
    m = ~np.isnan(oof); auc = roc_auc_score(y[m], oof[m])
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(2000):
        idx = rng.integers(0, m.sum(), m.sum())
        yv, pv = y[m][idx], oof[m][idx]
        if len(np.unique(yv)) < 2: continue
        boots.append(roc_auc_score(yv, pv))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    perms = [roc_auc_score(rng.permutation(y[m]), oof[m]) for _ in range(2000)]
    p = (np.array(perms) >= auc).mean()
    return {'features':int(keep.sum()),'AUC':auc,'CI_lo':lo,'CI_hi':hi,
            'perm_p':p,'oof':oof}

market_cols = [c for c in df_all2.columns
               if any(c.startswith(p) for p in ('eq_','etf_','fx_','oil_','gold_','emb_','vix_'))
               and not c.endswith('_n_obs')]
struct_cols = [c for c in df_all2.columns if c.startswith('st_mean_') or c == 'drive_mean']
debt_cols   = [c for c in df_all2.columns if c.startswith('d_mean_')]
traj_cols   = [c for c in df_all2.columns
               if c.startswith('st_slope_') or c.startswith('st_std_')
               or c == 'drive_slope' or c.startswith('d_slope_')]

print(f'\nfeatures: market={len(market_cols)} struct={len(struct_cols)} '
      f'debt={len(debt_cols)} traj={len(traj_cols)}', flush=True)

print(f'\n=== LOCO 4-way ablation (n_pos={int(df_all2.is_collapse.sum())}) ===',
      flush=True)
r_mkt = run_loco(df_all2, market_cols)
r_ms  = run_loco(df_all2, market_cols + struct_cols)
r_msd = run_loco(df_all2, market_cols + struct_cols + debt_cols)
r_all = run_loco(df_all2, market_cols + struct_cols + debt_cols + traj_cols)
# Plus structural-only (relevant for Tier B cases without market)
r_so  = run_loco(df_all2, struct_cols + debt_cols + traj_cols)

summary = pd.DataFrame([
    {'model':'market-only',                  **{k:v for k,v in r_mkt.items() if k != 'oof'}},
    {'model':'market+structural',            **{k:v for k,v in r_ms.items()  if k != 'oof'}},
    {'model':'market+structural+debt',       **{k:v for k,v in r_msd.items() if k != 'oof'}},
    {'model':'market+structural+debt+traj',  **{k:v for k,v in r_all.items() if k != 'oof'}},
    {'model':'structural+debt+traj (no mkt)',**{k:v for k,v in r_so.items()  if k != 'oof'}},
])
print(summary.to_string(index=False))
summary.to_csv(OUT / 'wave3_loco_summary.csv', index=False)

per = pd.DataFrame({
    'label': df_all2['label'], 'iso3': df_all2['iso3'],
    'ref_year': df_all2['ref_year'], 'collapse_type': df_all2['collapse_type'],
    'is_collapse': df_all2['is_collapse'],
    'oof_market': r_mkt['oof'], 'oof_ms': r_ms['oof'],
    'oof_msd': r_msd['oof'], 'oof_msdt': r_all['oof'],
    'oof_struct_only': r_so['oof'],
})
per.to_csv(OUT / 'wave3_loco_predictions.csv', index=False)

print('\n=== COLLAPSE CASES (sorted by full model, primary = oof_msdt) ===')
sel = per[per.is_collapse == 1].copy()
sel['oof_best'] = sel['oof_msdt'].fillna(sel['oof_struct_only'])
print(sel.sort_values('oof_best', ascending=False)[
    ['label','collapse_type','oof_market','oof_msdt','oof_struct_only']
].to_string(index=False))

# ============================================================
# Per-type AUC (na rovnakom OOF z full modelu; pre Tier B fallback na struct-only)
# ============================================================
print('\n=== Per-collapse-type AUC (full model, struct-only fallback) ===')
per['oof_used'] = per['oof_msdt'].fillna(per['oof_struct_only'])
type_summary = []
for ctype in sorted(per.dropna(subset=['collapse_type'])['collapse_type'].unique()):
    if ctype == 'control': continue
    mask = ((per.collapse_type == ctype) & per.is_collapse.eq(1)) | (per.is_collapse == 0)
    sub = per[mask & per.oof_used.notna()]
    if sub.is_collapse.sum() < 1: continue
    try:
        auc_t = roc_auc_score(sub.is_collapse, sub.oof_used)
    except Exception:
        auc_t = np.nan
    n_pos_t = int(sub.is_collapse.sum())
    type_summary.append({'collapse_type': ctype, 'n_pos': n_pos_t, 'AUC': auc_t})
df_type = pd.DataFrame(type_summary).sort_values('AUC', ascending=False)
print(df_type.to_string(index=False))
df_type.to_csv(OUT / 'wave3_per_type_auc.csv', index=False)

print('\n[done]', flush=True)
