"""Pre-populate data/raw/markets/ and data/raw/gdelt/ for notebook 15.

Run once; afterwards notebook 15 runs fully offline (it checks `fp.exists()` first).
"""
from pathlib import Path
import time, sys, subprocess
from urllib.parse import quote

for pkg in ['yfinance', 'pandas', 'pyarrow', 'requests']:
    try:
        __import__(pkg)
    except ImportError:
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', pkg])

import yfinance as yf
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
MK = ROOT / 'data' / 'raw' / 'markets'
GD = ROOT / 'data' / 'raw' / 'gdelt'
MK.mkdir(parents=True, exist_ok=True); GD.mkdir(parents=True, exist_ok=True)

CASES = [
    ('EGY_2011','Egypt','2011-01-25','^CASE30','EGPUSD=X','GAF'),
    ('TUN_2011','Tunisia','2010-12-17','^TUNINDEX','TNDUSD=X','GAF'),
    ('LBN_2019','Lebanon','2019-10-17',None,'LBPUSD=X','GAF'),
    ('UKR_2014','Ukraine','2014-02-22',None,'UAHUSD=X','RSX'),
    ('VEN_2014','Venezuela','2014-02-12',None,None,'ILF'),
    ('RUS_2014','Russia','2014-03-01','IMOEX.ME','RUBUSD=X','RSX'),
    ('IRQ_2003','Iraq','2003-03-20',None,None,None),
    ('LBY_2011','Libya','2011-02-17',None,None,'GAF'),
    ('SYR_2011','Syria','2011-03-15',None,None,'GAF'),
    ('YEM_2014','Yemen','2014-09-21',None,None,'GAF'),
    ('THA_2014','Thailand-coup','2014-05-22','^SET.BK','THBUSD=X','EEM'),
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
GLOBAL_BENCHMARKS = ['CL=F','GC=F','EMB','^VIX']
FIPS = {
    'Egypt':'EG','Tunisia':'TS','Lebanon':'LE','Ukraine':'UP','Venezuela':'VE',
    'Russia':'RS','Iraq':'IZ','Libya':'LY','Syria':'SY','Yemen':'YM',
    'Thailand-coup':'TH','Turkey-coup-attempt':'TU',
    'USA':'US','UK':'UK','Germany':'GM','Japan':'JA','Australia':'AS',
    'SaudiAr':'SA','Malaysia':'MY','Indonesia':'ID','Brazil':'BR','Mexico':'MX',
    'SouthAfrica':'SF','India':'IN',
}


def fetch_ticker(t):
    fp = MK / f'{t.replace("^","_").replace("=","_").replace(".","_")}.parquet'
    if fp.exists():
        return 'cache'
    for attempt in range(4):
        try:
            df = yf.download(t, start='1995-01-01', end='2024-12-31',
                             progress=False, auto_adjust=True, threads=False)
            if df is None or df.empty:
                return 'empty'
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df = df[['Close']].rename(columns={'Close': t}).dropna()
            df.to_parquet(fp)
            return f'OK ({len(df)})'
        except Exception as e:
            time.sleep(3 * (attempt + 1))
    return 'FAIL'


def fetch_gdelt(fips, start_dt, end_dt):
    key = f'{fips}_{start_dt.strftime("%Y%m%d")}_{end_dt.strftime("%Y%m%d")}'
    fp = GD / f'{key}.parquet'
    if fp.exists():
        return 'cache'
    q = quote(f'theme:PROTEST sourcecountry:{fips}')
    url = (f'https://api.gdeltproject.org/api/v2/doc/doc?query={q}'
           f'&mode=timelinevolraw'
           f'&startdatetime={start_dt.strftime("%Y%m%d")}000000'
           f'&enddatetime={end_dt.strftime("%Y%m%d")}235959&format=json')
    for attempt in range(6):
        try:
            r = requests.get(url, timeout=30)
            if r.status_code == 429:
                time.sleep(8 + 4 * attempt); continue
            r.raise_for_status()
            js = r.json()
            tl = js.get('timeline', [])
            if not tl or not tl[0].get('data'):
                df = pd.DataFrame(columns=['date','count'])
            else:
                df = pd.DataFrame(tl[0]['data'])
                df['date'] = pd.to_datetime(df['date'].str[:8], format='%Y%m%d')
                df = df[['date','value']].rename(columns={'value':'count'})
            df.to_parquet(fp); time.sleep(7); return f'OK ({len(df)})'
        except Exception:
            time.sleep(5 * (attempt + 1))
    return 'FAIL'


def gdelt_window(ref_date):
    end = pd.Timestamp(ref_date) - pd.Timedelta(days=1)
    if end < pd.Timestamp('2017-01-01'):
        return None
    start = max(end - pd.Timedelta(days=int(365.25 * 2)), pd.Timestamp('2017-01-01'))
    return start, end


# 1. Markets
tickers = set(GLOBAL_BENCHMARKS)
for c in CASES: tickers.update(t for t in c[3:] if t)
for c in CONTROLS: tickers.update(t for t in c[1:] if t)

print(f'=== MARKETS ({len(tickers)} tickers) ===')
for t in sorted(tickers):
    print(f'  {t:14s} {fetch_ticker(t)}')

# 2. GDELT
print(f'\n=== GDELT ===')
labels = [(c[1], c[2]) for c in CASES] + \
         [(name, f'{yr}-06-30') for (name,*_) in CONTROLS for yr in CONTROL_REF_YEARS]
for country, ref in labels:
    fips = FIPS.get(country)
    if not fips:
        print(f'  -- {country}: no FIPS'); continue
    win = gdelt_window(ref)
    if not win:
        print(f'  -- {country} {ref}: pre-2017'); continue
    print(f'  {country:22s} {ref}  {fetch_gdelt(fips, *win)}')

print('\nDONE')
print(f'markets cache: {len(list(MK.glob("*.parquet")))}')
print(f'gdelt cache:   {len(list(GD.glob("*.parquet")))}')
