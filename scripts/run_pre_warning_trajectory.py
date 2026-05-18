"""Look BEFORE the 2y pre-collapse window: does the composite/drive D show an
earlier inflection at ref-5y or ref-7y? Is there a 'warning before the warning'?

For each case + control: compute drive D, A, H, debt indicators for each year
from ref-10 to ref-1. Plot collapse cohort vs control cohort, find inflection.
"""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / 'data' / 'processed'
OUT  = ROOT / 'output'
FIG  = OUT / 'figures'

CASES = [
    ('EGY_2011','Egypt',    2011,'EGY'),
    ('TUN_2011','Tunisia',  2011,'TUN'),
    ('LBN_2019','Lebanon',  2019,'LBN'),
    ('UKR_2014','Ukraine',  2014,'UKR'),
    ('VEN_2014','Venezuela',2014,'VEN'),
    ('RUS_2014','Russia',   2014,'RUS'),
    ('IRQ_2003','Iraq',     2003,'IRQ'),
    ('LBY_2011','Libya',    2011,'LBY'),
    ('SYR_2011','Syria',    2011,'SYR'),
    ('YEM_2014','Yemen',    2014,'YEM'),
    ('THA_1997','Thailand', 1997,'THA'),
    ('IDN_1998','Indonesia',1998,'IDN'),
    ('KOR_1997','Korea',    1997,'KOR'),
    ('ARG_2001','Argentina',2001,'ARG'),
    ('MEX_1994','Mexico',   1994,'MEX'),
]
CONTROL_ISO = ['USA','GBR','DEU','JPN','AUS','SAU','MYS','BRA','MEX','ZAF','IND']
CONTROL_REF_YEARS = [2005, 2007, 2013, 2017, 2018]

panel = pd.read_csv(PROC / 'state_panel_debt.csv')
panel['drive'] = panel['eps']*(1-panel['H']) - panel['kappa']*(1-panel['gamma'])

LAG_RANGE = range(-10, 0)  # ref-10 to ref-1

def per_year_signal(iso3, ref_year, signal):
    rows = []
    for lag in LAG_RANGE:
        y = ref_year + lag
        sub = panel[(panel.iso3 == iso3) & (panel.year == y)]
        rows.append({'lag': lag, 'value': sub[signal].mean() if not sub.empty else np.nan})
    return pd.DataFrame(rows)

# Collect trajectories
signals = ['drive', 'A', 'H', 'eps', 'kappa', 'gamma',
           'gov_debt', 'ext_debt', 'priv_credit', 'curr_account', 'interest_revenue']

print('=== Mean trajectory: collapse vs control ===\n')

results = {}
for sig in signals:
    coll_traj = []
    for label, country, ref, iso3 in CASES:
        traj = per_year_signal(iso3, ref, sig)
        coll_traj.append(traj.set_index('lag')['value'])
    coll_df = pd.concat(coll_traj, axis=1)
    coll_df.columns = [c[0] for c in CASES]

    ctrl_traj = []
    for iso3 in CONTROL_ISO:
        for ref in CONTROL_REF_YEARS:
            traj = per_year_signal(iso3, ref, sig)
            ctrl_traj.append(traj.set_index('lag')['value'])
    ctrl_df = pd.concat(ctrl_traj, axis=1)

    coll_mean = coll_df.mean(axis=1, skipna=True)
    coll_std  = coll_df.std(axis=1,  skipna=True)
    ctrl_mean = ctrl_df.mean(axis=1, skipna=True)
    ctrl_std  = ctrl_df.std(axis=1,  skipna=True)
    n_coll = coll_df.notna().sum(axis=1)
    n_ctrl = ctrl_df.notna().sum(axis=1)

    diff = coll_mean - ctrl_mean
    # Z-like separation
    pooled = np.sqrt(coll_std**2/n_coll + ctrl_std**2/n_ctrl)
    z = diff / pooled
    results[sig] = pd.DataFrame({
        'lag': list(LAG_RANGE),
        'coll_mean': coll_mean.values, 'coll_std': coll_std.values, 'n_coll': n_coll.values,
        'ctrl_mean': ctrl_mean.values, 'ctrl_std': ctrl_std.values, 'n_ctrl': n_ctrl.values,
        'diff': diff.values, 'z_sep': z.values,
    })

# Print compact table — z separation per signal per lag
print(f'{"signal":18s}' + ''.join(f'{l:>7d}' for l in LAG_RANGE))
print('-' * (18 + 7*len(LAG_RANGE)))
for sig in signals:
    z_vals = results[sig]['z_sep'].values
    line = f'{sig:18s}' + ''.join(
        f'{v:>7.2f}' if np.isfinite(v) else '   nan ' for v in z_vals
    )
    print(line)

# Save consolidated
all_rows = []
for sig, df in results.items():
    df = df.copy(); df['signal'] = sig
    all_rows.append(df)
big = pd.concat(all_rows, ignore_index=True)
big.to_csv(OUT / 'pre_warning_trajectory.csv', index=False)

# Identify earliest year with |z| > 1 for each signal
print('\n=== Earliest year (lag) with |z_separation| > 1.0 ===')
for sig in signals:
    z = results[sig]['z_sep'].values
    lags = list(LAG_RANGE)
    found = [(lags[i], z[i]) for i,v in enumerate(z) if np.isfinite(v) and abs(v) >= 1.0]
    if found:
        first = found[0]
        print(f'  {sig:20s}  first |z|>1 at lag {first[0]:+3d}y  (z={first[1]:+.2f})')
    else:
        print(f'  {sig:20s}  never crosses |z|=1')

# Plot
fig, axes = plt.subplots(3, 4, figsize=(16, 10), sharex=True)
key_sigs = ['drive','A','H','eps','kappa','gamma','gov_debt','ext_debt','priv_credit','curr_account','interest_revenue']
for ax, sig in zip(axes.flat, key_sigs):
    df = results[sig]
    x = df['lag']
    ax.plot(x, df['coll_mean'], 'o-', color='crimson',   label='collapse', lw=1.5)
    ax.fill_between(x, df['coll_mean']-df['coll_std']/np.sqrt(df['n_coll']),
                       df['coll_mean']+df['coll_std']/np.sqrt(df['n_coll']),
                    color='crimson', alpha=0.15)
    ax.plot(x, df['ctrl_mean'], 's-', color='steelblue', label='control',  lw=1.2)
    ax.fill_between(x, df['ctrl_mean']-df['ctrl_std']/np.sqrt(df['n_ctrl']),
                       df['ctrl_mean']+df['ctrl_std']/np.sqrt(df['n_ctrl']),
                    color='steelblue', alpha=0.15)
    ax.axvline(-2, color='gray', linestyle=':', lw=0.8, label='-2y (warning window)')
    ax.set_title(sig, fontsize=10)
    ax.legend(fontsize=7); ax.grid(alpha=0.3)
axes[-1,-1].axis('off')
fig.suptitle('Pre-warning trajectory: 10 years before collapse vs stable controls', fontsize=12)
plt.tight_layout()
plt.savefig(FIG / 'pre_warning_trajectory.png', dpi=120)
print(f'\nSaved figure: {FIG / "pre_warning_trajectory.png"}')

# Detect inflection — biggest |Δ z_sep| between consecutive lags
print('\n=== Biggest jump in z_separation (inflection candidate) ===')
for sig in signals:
    z = results[sig]['z_sep'].values
    if np.isnan(z).all(): continue
    dz = np.diff(z)
    if np.isnan(dz).all(): continue
    i = np.nanargmax(np.abs(dz))
    lag_from = list(LAG_RANGE)[i]
    lag_to = list(LAG_RANGE)[i+1]
    print(f'  {sig:20s}  biggest jump: lag {lag_from:+d} -> {lag_to:+d}  Δz = {dz[i]:+.2f}')
