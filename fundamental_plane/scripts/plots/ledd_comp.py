'''
Compare Eddington ratios values derived from X-ray and OIII for sources in ETHER-FP.
'''
import numpy as np
import pandas as pd
import ETHER_Functions as ether
import matplotlib.pyplot as plt

# Read ETHER-FP and mask
master = pd.read_csv('/Users/vicentearratiacarrasco/Documents/work/g9/etheranalysis/fundamental_plane/out/sample/ether_fp.csv', float_precision = 'round_trip')
master = master[master['LOGO3lEDD'].notna() & master['LOGXlEDD'].notna()]

# AGN type masks
sy1 = master['AGNTYPE'] == 1
sy2 = master['AGNTYPE'] == 2
blazar = (master['AGNTYPE'] == 3) | (master['AGNTYPE'] == 4)
liner = master['AGNTYPE'] == 5
qso = master['AGNTYPE'] == 6
radio = master['AGNTYPE'] == 7
agn = master['AGNTYPE'] == 8
qso1 = master['AGNTYPE'] == 9
rlqso = master['AGNTYPE'] == 22
other_agn = ~(sy1 | sy2 | liner | blazar | qso | radio | qso1)

# x = np.log10(((10**-4.621)*(master['LUMO3']**1.17))/ether.get_lum_edd(master['MBH']))
x = np.log10(((10**28.170)*(master['Z']**1.751)*(master['LUMO3']**0.425))/ether.get_lum_edd(master['MBH']))
rmse = 0.964

# Plot data
# for color, cbar_label, path_label in zip([master['MBH'], np.log10(master['Z'])], [r'$\log(M_{\rm{BH}})$', r'$\log(z)$'], ['mbh', 'z']):
    # sc = plt.scatter(x, master['LOGXlEDD'], c = color, s = 15, edgecolors = 'k', linewidths = 0.5)
    # plt.colorbar(sc, label = cbar_label).ax.yaxis.label.set_size(15)
    # plt.clf()

# For different AGN types
plt.scatter(x[other_agn], master['LOGXlEDD'][other_agn], s = 15, edgecolors = 'k', linewidths = 0.5, label = 'Other_agn')
plt.scatter(x[sy2], master['LOGXlEDD'][sy2], s = 15, edgecolors = 'k', linewidths = 0.5, label = 'Seyfert 2')
plt.scatter(x[sy1], master['LOGXlEDD'][sy1], s = 15, edgecolors = 'k', linewidths = 0.5, label = 'Seyfert 1')
plt.scatter(x[blazar], master['LOGXlEDD'][blazar], s = 15, edgecolors = 'k', linewidths = 0.5, label = 'Blazar')
plt.scatter(x[qso], master['LOGXlEDD'][qso], s = 15, edgecolors = 'k', linewidths = 0.5, label = 'QSO')
plt.scatter(x[liner], master['LOGXlEDD'][liner], s = 15, edgecolors = 'k', linewidths = 0.5, label = 'LINER')

# Plotting the 1:1 line and RMSE
plt.plot(np.array([min(x), max(x)]), np.array([min(x), max(x)]), c = 'k', label = '1:1', linestyle = '--', linewidth = 1, zorder = -1)
plt.fill_between(np.array([min(x), max(x)]), np.array([min(x), max(x)]) - rmse, np.array([min(x), max(x)]) + rmse, color = 'grey', alpha = 0.3, label = fr'RMSE ($\pm{rmse:.3f}$ dex)', zorder = -2)

# Plot parameters
plt.ylabel(r'$\log(l_{\rm{Edd, X}})$', fontsize = 15)
plt.xlabel(r'$\log(l_{\rm{Edd, OIII}})$', fontsize = 15)

plt.xlim(min(x), max(x))
plt.legend(loc = 'upper left', fontsize = 8)
plt.grid(alpha = 0.3)
plt.tight_layout()

# Save the figure
plt.savefig(f'/Users/vicentearratiacarrasco/Documents/work/g9/etheranalysis/fundamental_plane/out/plots/ledd_comp.png', dpi = 300)
# plt.savefig(f'/Users/vicentearratiacarrasco/Documents/work/g9/etheranalysis/fundamental_plane/out/plots/ledd_comp_{path_label}_cbar.png', dpi = 300)