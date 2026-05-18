"""Regenerate the 5 PNGs referenced by hypothesis/v3/paper.tex.

Run after the main pipeline so the underlying CSVs exist:
  - output/wave3_per_type_auc.csv
  - output/wave4_did_per_type.csv
  - output/wave7b_fertility_global.csv
  - output/wave7c_demographic_drive.csv
  - output/wave7d_granger.csv

Writes:
  - output/figures/wave3_per_type_auc.png
  - output/figures/wave4_did_by_type.png
  - output/figures/wave7_tfr_vs_A.png
  - output/figures/wave7_drive_crossover.png
  - output/figures/wave7d_granger_lag_profile.png
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
OUT  = ROOT / 'output'
FIG  = OUT / 'figures'
FIG.mkdir(parents=True, exist_ok=True)


def fig_wave3_per_type():
    df = pd.read_csv(OUT / 'wave3_per_type_auc.csv').sort_values('AUC')
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(df['collapse_type'], df['AUC'], color='steelblue')
    ax.axvline(0.5, color='grey', ls=':', lw=0.8, label='chance')
    ax.axvline(0.75, color='orange', ls='--', lw=0.8, label='classic EWS')
    for y, (a, n) in enumerate(zip(df['AUC'], df['n_pos'])):
        ax.text(min(a + 0.02, 1.02), y, f'n={n}', va='center', fontsize=8)
    ax.set_xlim(0, 1.15)
    ax.set_xlabel('LOCO-CV AUC')
    ax.set_title('Wave 3: per-collapse-type AUC (market+structural sub-model)')
    ax.legend(loc='lower right', fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / 'wave3_per_type_auc.png', dpi=120)
    plt.close(fig)


def fig_wave4_by_type():
    df = pd.read_csv(OUT / 'wave4_did_per_type.csv').sort_values('did_drive_filled')
    fig, ax = plt.subplots(figsize=(8, 4.5))
    colors = ['firebrick' if p < 0.05 else 'lightgrey'
              for p in df['p_drive_filled']]
    ax.barh(df['collapse_type'], df['did_drive_filled'],
            xerr=df['se_drive_filled'], color=colors, ecolor='black',
            error_kw={'lw': 0.8})
    ax.axvline(0, color='black', lw=0.6)
    for y, (d, p) in enumerate(zip(df['did_drive_filled'], df['p_drive_filled'])):
        sig = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else ''
        if sig:
            ax.text(d + 0.002 * np.sign(d), y, sig, va='center', fontsize=10)
    ax.set_xlabel(r'DiD $\Delta\Delta$ drive (peer - matched control)')
    ax.set_title('Wave 4: network DiD on drive, per collapse type')
    fig.tight_layout()
    fig.savefig(FIG / 'wave4_did_by_type.png', dpi=120)
    plt.close(fig)


def fig_wave7_tfr_vs_A():
    df = pd.read_csv(OUT / 'wave7b_fertility_global.csv')
    fig, ax1 = plt.subplots(figsize=(8, 4))
    ax1.plot(df['year'], df['tfr_popmean'], color='steelblue', lw=1.6, label='TFR (pop-weighted)')
    ax1.set_ylabel('TFR (births / woman)', color='steelblue')
    ax1.tick_params(axis='y', labelcolor='steelblue')
    ax2 = ax1.twinx()
    ax2.plot(df['year'], df['A_mean'], color='firebrick', lw=1.6, label='A (mean)')
    ax2.set_ylabel('A (mean across countries)', color='firebrick')
    ax2.tick_params(axis='y', labelcolor='firebrick')
    ax1.set_xlabel('year')
    ax1.set_title('Wave 7: global TFR vs asymmetry A (1960–2023)')
    fig.tight_layout()
    fig.savefig(FIG / 'wave7_tfr_vs_A.png', dpi=120)
    plt.close(fig)


def fig_wave7_drive_crossover():
    df = pd.read_csv(OUT / 'wave7c_demographic_drive.csv')
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(df['year'], df['drive_demo'], color='darkorange', lw=1.6,
            label=r'$D_{\mathrm{demo}}$ (with $H_{\mathrm{demo}}=\mathrm{TFR}/6$)')
    ax.plot(df['year'], df['drive_filled_mean'], color='steelblue', lw=1.4,
            ls='--', label=r'$D$ (medical $H$, original)')
    ax.axhline(0, color='black', lw=0.6)
    # Mark 1990 cross-over
    ax.axvline(1990, color='grey', ls=':', lw=0.8)
    ax.text(1990.5, ax.get_ylim()[1] * 0.85, '1990 cross-over',
            fontsize=8, color='grey')
    ax.set_xlabel('year')
    ax.set_ylabel('global drive')
    ax.set_title('Wave 7c: demographic vs medical drive — sign cross-over at 1990')
    ax.legend(loc='upper right', fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / 'wave7_drive_crossover.png', dpi=120)
    plt.close(fig)


def fig_wave7d_granger():
    df = pd.read_csv(OUT / 'wave7d_granger.csv')
    pairs = [('d_tfr', 'd_A', 'TFR → A'),
             ('d_A', 'd_tfr', 'A → TFR'),
             ('d_lnpat', 'd_A', 'patents → A'),
             ('d_lnpat', 'd_tfr', 'patents → TFR')]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    colors = ['firebrick', 'navy', 'darkorange', 'forestgreen']
    for (c, e, lab), col in zip(pairs, colors):
        sub = df[(df['cause'] == c) & (df['effect'] == e)].sort_values('lag')
        if not len(sub):
            continue
        ax.plot(sub['lag'], sub['p'], '-o', ms=4, color=col, label=lab)
    ax.axhline(0.05, color='grey', ls='--', lw=0.8, label='p=0.05')
    ax.set_yscale('log')
    ax.set_xlabel('lag (years)')
    ax.set_ylabel('Granger F-test p (log scale)')
    ax.set_title('Wave 7d: Granger p-values vs lag (global differenced series, n=63)')
    ax.legend(loc='upper right', fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / 'wave7d_granger_lag_profile.png', dpi=120)
    plt.close(fig)


if __name__ == '__main__':
    fig_wave3_per_type()
    fig_wave4_by_type()
    fig_wave7_tfr_vs_A()
    fig_wave7_drive_crossover()
    fig_wave7d_granger()
    print('wrote 5 figures under', FIG)
