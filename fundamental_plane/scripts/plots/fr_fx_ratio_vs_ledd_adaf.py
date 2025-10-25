import glob
import numpy as np
import pandas as pd
import ETHER_Functions as ether
import matplotlib.pyplot as plt

# Import data
df = pd.read_csv('/Users/vicentearratiacarrasco/Documents/work/g9/etheranalysis/fundamental_plane/out/sample/ether_fp.csv')
# adaf = pd.read_csv('/Users/vicentearratiacarrasco/Documents/tesis/sed_modelling/adaf/templates/mbh_1000000.0.csv')

# mbh_vec = pd.read_csv('/Users/vicentearratiacarrasco/Documents/tesis/sed_modelling/adaf/templates/mbh_vec.csv', float_precision = 'round_trip')['MBH']
mdot_vec = np.log10(pd.read_csv('/Users/vicentearratiacarrasco/Documents/tesis/sed_modelling/adaf/templates/mdot_vec.csv', float_precision = 'round_trip')['MDOT'])
nu_vec = pd.read_csv('/Users/vicentearratiacarrasco/Documents/tesis/sed_modelling/adaf/templates/nu_vec.csv', float_precision = 'round_trip')['FREQ']

# Mask data
freq = 230
flux_det = df[f'FLUX{freq}LIM'] == 0
df = df[flux_det]

jet = df['JETPUB'].notna()

# Axis data
freq_ledd = 'X' # Options: 'X', 'O3', 'BOL'
l_edd = df[f'LOG{freq_ledd}lEDD'] + 1
# f_ratio = np.log10((df[f'FLUX{freq}'])/((df['FLUXXRAY']/df['FREQXRAY'])*1e26)) - 7
f_ratio = np.log10((df[f'FLUX{freq}']*(freq*1e9)/1e26)/df['FLUXXRAY'])
color = np.log10(df['Z'])
# color = df['MBH']

# Plot parameters
fig, ax = plt.subplots(figsize = (8, 6))

# Data
sc = ax.scatter(l_edd, f_ratio, c = color, s = 100, edgecolor = 'k', linewidth = 0.5, alpha = 0.9, vmin = -4, vmax = np.log10(0.05))
ax.scatter(l_edd[jet], f_ratio[jet], facecolor = 'none', label = 'Jetted', edgecolor = 'r', linewidth = 1, s = 100)

# ADAF tracks
mbh = [1000000.0, 10023075.482838644, 100462042.1346811, 1006938631.476025, 10092621909.870483, 100000000000.0]

for m in mbh:
    adaf = pd.read_csv(f'/Users/vicentearratiacarrasco/Documents/tesis/sed_modelling/adaf/templates/mbh_{m}.csv', float_precision = 'round_trip')
    idx_230 = ether.closest_idx(nu_vec, freq*1e9)
    idx_xray = ether.closest_idx(nu_vec, 1e18)
    adaf_f_ratio = np.log10(adaf[f'{idx_230}']/adaf[f'{idx_xray}'])
    ax.plot(mdot_vec, adaf_f_ratio, linestyle = '-', linewidth = 1.5, label = f'ADAF track ($M_{{BH}}$ = {np.log10(m):.1f})', zorder = -1)

# Kawamuro et al. (2022) fit
ax.axhline(y = -4.5, color = 'k', linestyle = '--', linewidth = 1.5, label = 'Kawamuro et al. (2022)', zorder = -2)

# Other parameters
ax.set_xlabel(fr'$\log(l_{{EDD, {freq_ledd}}})$', fontsize = 20)
ax.set_ylabel(fr'$\log(S_{{{freq}}}/S_{{X}})$', fontsize = 20)
# ax.set_xlim(-11, 3)
# ax.set_ylim(-4.8, None)
ax.legend(loc = 'lower left', prop = {'size': 8}, ncol = 1)
ax.tick_params(axis = 'both', which = 'major', labelsize = 15)

cbar = plt.colorbar(sc)
cbar.set_label(fr'$\log(z)$', fontsize = 20)
cbar.ax.tick_params(labelsize = 15)

plt.tight_layout()

plt.savefig(f'/Users/vicentearratiacarrasco/Documents/work/g9/etheranalysis/fundamental_plane/out/plots/f{freq}_fx_ratio_vs_ledd_{freq_ledd.lower()}.png', dpi = 300)