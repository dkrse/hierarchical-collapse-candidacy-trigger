"""Wave 7c — reformuluje H ako selekčný pool (H_demo = TFR/6, clip to 1) a
prepočíta drive D_demo = eps*(1 - H_demo) - kappa*(1 - gamma_filled) globálne.

Vstup:  output/wave7b_fertility_global.csv (z run_wave7b_fertility_trend.py)
Výstup: output/wave7c_demographic_drive.csv s columnmi
        year, tfr_popmean, H_demo, drive_demo, drive_filled_mean, A_mean

(Pôvodný wave7c skript chýbal v repe; obnovené podľa §5.10g v
hypothesis/v2/draft-sk.md a podľa schémy ktorú čerpá run_wave7d_granger.py.)
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
OUT  = ROOT / 'output'

src = OUT / 'wave7b_fertility_global.csv'
if not src.exists():
    raise SystemExit(f'missing input: {src} — run scripts/run_wave7b_fertility_trend.py first')

w7b = pd.read_csv(src)

# H_demo: capacity of selection pool, capped at 1 (TFR=6 ≈ pre-industrial max).
H_demo = np.clip(w7b['tfr_popmean'].values / 6.0, 0.0, 1.0)

# drive_demo: re-derived drive using H_demo in place of medical H.
drive_demo = (w7b['eps_mean'].values * (1.0 - H_demo)
              - w7b['kappa_mean'].values * (1.0 - w7b['gamma_filled_mean'].values))

out = pd.DataFrame({
    'year':              w7b['year'].values,
    'tfr_popmean':       w7b['tfr_popmean'].values,
    'H_demo':            H_demo,
    'drive_demo':        drive_demo,
    'drive_filled_mean': w7b['drive_filled_mean'].values,
    'A_mean':            w7b['A_mean'].values,
})
out.to_csv(OUT / 'wave7c_demographic_drive.csv', index=False)
print(f'wrote {OUT / "wave7c_demographic_drive.csv"}  shape={out.shape}')

# Decadal summary mirroring draft-sk.md §5.10g table.
print('\n=== DECADAL DEMOGRAPHIC DRIVE ===')
out['decade'] = (out['year'] // 10) * 10
dec = out.groupby('decade').agg(
    tfr=('tfr_popmean','mean'),
    H_demo=('H_demo','mean'),
    D_demo=('drive_demo','mean'),
    D_filled=('drive_filled_mean','mean'),
    A=('A_mean','mean'),
).round(4)
print(dec.to_string())

# Level correlation D_demo vs A (lagged + same-year), per draft-sk.md.
print('\n=== Pearson r: D_demo vs A_mean (level) ===')
df_a = out[['year','drive_demo','A_mean']].dropna()
for lag in [0, 5, 10, 15]:
    if lag == 0:
        x = df_a['drive_demo'].values
        y = df_a['A_mean'].values
    else:
        x = df_a['drive_demo'].values[:-lag]
        y = df_a['A_mean'].values[lag:]
    if len(x) < 10:
        continue
    pr, pp = stats.pearsonr(x, y)
    print(f'  lag={lag:2d}y: r={pr:+.3f}  p={pp:.2e}  n={len(x)}')

print('\n[done]')
