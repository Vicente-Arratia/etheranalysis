import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Functions & Globals
def get_kx(lumx, a = 15.33, b = 11.48, c = 16.2, solar_lum = 3.826e33):
    '''
    Calculate hard X-ray bolometric correction from hard X-ray luminosity.
    Reference: Uses Eq. 3 of Duras et al. 2020. See Table 1 for coefficients.

    Parameters:
    -----------

    lumx : float or array-like
        X-ray luminosity in erg/s, in the 2-10 keV band.

    a : float, optional
        Coefficient a in the bolometric correction formula (default is 15.33)

    b : float, optional
        Coefficient b in the bolometric correction formula (default is 11.48)

    c : float, optional
        Coefficient c in the bolometric correction formula (default is 16.2)

    solar_lum : float, optional
        Solar luminosity in erg/s (default is 3.826e33)

    Returns:
    --------
    float or array-like
        Bolometric correction factor(s)
    '''
    return a*(1+((np.log10(lumx/solar_lum)/b)**c))

# Read data and mask
df = pd.read_csv('/Users/vicentearratiacarrasco/Documents/work/g9/etheranalysis/fundamental_plane/out/sample/ether_fp.csv', float_precision='round_trip')
df = df[df['LUMX'].notna() & df['LUMO3'].notna()]

# AGN type masks
sy1 = df['AGNTYPE'] == 1
sy2 = df['AGNTYPE'] == 2
blazar = (df['AGNTYPE'] == 3) | (df['AGNTYPE'] == 4)
liner = df['AGNTYPE'] == 5
qso = df['AGNTYPE'] == 6
radio = df['AGNTYPE'] == 7
agn = df['AGNTYPE'] == 8
qso1 = df['AGNTYPE'] == 9
rlqso = df['AGNTYPE'] == 22
other_agn = ~(sy1 | sy2 | liner | blazar | qso | radio | qso1)

# Galaxy morphology masks
et = (df['T'] >= -6) & (df['T'] <= -1)
lt = (df['T'] >= 0) & (df['T'] <= 9)
other_morph = ~(et | lt)

# Calculate bolometric luminosities
xlbol = get_kx(df['LUMX'])*df['LUMX']
# o3lbol = (10**-4.621)*(df['LUMO3']**1.17)
o3lbol = (10**28.170)*(df['Z']**1.751)*(df['LUMO3']**0.425)
rmse = 0.964

# Calculate the ratio of bolometric luminosities
y = xlbol/o3lbol

# Plotting of ratio vs various parameters
for x, plot_label, path_label in zip([10**df['MBH'], df['Z'], df['LUMO3'], df['LUMX']], [r'$M_{\rm{BH}}$ $[M_{\odot}]$', r'Z', r'$L_{\rm{[O III]}}$ [erg/s]', r'$L_{X}$ [erg/s]'], ['mbh', 'z', 'lo3', 'lx']):
    # Scatter plot for different AGN types
    plt.scatter(x[other_agn], y[other_agn], s = 15, edgecolors = 'k', linewidths = 0.5, label = 'Other')
    plt.scatter(x[sy2], y[sy2], s = 15, edgecolors = 'k', linewidths = 0.5, label = 'Seyfert 2')
    plt.scatter(x[sy1], y[sy1], s = 15, edgecolors = 'k', linewidths = 0.5, label = 'Seyfert 1')
    plt.scatter(x[blazar], y[blazar], s = 15, edgecolors = 'k', linewidths = 0.5, label = 'Blazar')
    plt.scatter(x[qso], y[qso], s = 15, edgecolors = 'k', linewidths = 0.5, label = 'QSO')
    plt.scatter(x[liner], y[liner], s = 15, edgecolors = 'k', linewidths = 0.5, label = 'LINER')

    # Set plot parameters
    plt.ylabel(r'$L_{\rm{Bol, X}}/L_{\rm{Bol, OIII}}$', fontsize = 14)
    plt.xlabel(plot_label, fontsize = 14)

    plt.yscale('log')
    plt.xscale('log')

    plt.grid(alpha = 0.3)
    plt.legend(fontsize = 8, loc = 'best')
    plt.tight_layout()
    
    # Save the plot
    plt.savefig(f'/Users/vicentearratiacarrasco/Documents/work/g9/etheranalysis/fundamental_plane/out/plots/lbol_ratio_vs_{path_label}.png', dpi = 300)
    plt.clf()

# Plotting bolometric luminosity comparison between OIII and X-ray
# For different AGN types
plt.scatter(o3lbol[other_agn], xlbol[other_agn], s = 15, edgecolors = 'k', linewidths = 0.5, label = 'Other')
plt.scatter(o3lbol[sy2], xlbol[sy2], s = 15, edgecolors = 'k', linewidths = 0.5, label = 'Seyfert 2')
plt.scatter(o3lbol[sy1], xlbol[sy1], s = 15, edgecolors = 'k', linewidths = 0.5, label = 'Seyfert 1')
plt.scatter(o3lbol[blazar], xlbol[blazar], s = 15, edgecolors = 'k', linewidths = 0.5, label = 'Blazar')
plt.scatter(o3lbol[qso], xlbol[qso], s = 15, edgecolors = 'k', linewidths = 0.5, label = 'QSO')
plt.scatter(o3lbol[liner], xlbol[liner], s = 15, edgecolors = 'k', linewidths = 0.5, label = 'LINER')
plt.scatter(o3lbol[radio], xlbol[radio], s = 15, edgecolors = 'k', linewidths = 0.5, label = 'Radio Galaxy')
plt.scatter(o3lbol[qso1], xlbol[qso1], s = 15, edgecolors = 'k', linewidths = 0.5, label = 'QSO Type 1')
plt.scatter(o3lbol[rlqso], xlbol[rlqso], s = 15, edgecolors = 'k', linewidths = 0.5, label = 'RL QSO')
plt.scatter(o3lbol[agn], xlbol[agn], s = 15, edgecolors = 'k', linewidths = 0.5, label = 'AGN')

# For different galaxy morphologies
# plt.scatter(o3lbol[et], xlbol[et], s = 15, edgecolors = 'k', linewidths = 0.5, label = 'Early-type')
# plt.scatter(o3lbol[lt], xlbol[lt], s = 15, edgecolors = 'k', linewidths = 0.5, label = 'Late-type')
# plt.scatter(o3lbol[other_morph], xlbol[other_morph], s = 15, edgecolors = 'k', linewidths = 0.5, label = 'Other')

# Convert to log space for proper error bands
x_fill = np.array([min(o3lbol), max(o3lbol)])
y_fill = x_fill  # 1:1 line
y_lower = 10**(np.log10(y_fill) - rmse)  # subtract rmse in log space
y_upper = 10**(np.log10(y_fill) + rmse)  # add rmse in log space

# Plot the 1:1 line and error bands
plt.plot(x_fill, x_fill, 
         c='k', lw=1, label='1:1', linestyle='--', zorder=1)

plt.fill_between(x_fill, y_lower, y_upper, 
                 color='grey', alpha=0.3, 
                 label=fr'RMSE ($\pm{rmse:.3f}$ dex)', 
                 zorder=-2)

# Set plot parameters
plt.ylabel(r'$L_{\rm{Bol}} (L_{\rm{X}})$ [erg/s]', fontsize = 14)
plt.xlabel(r'$L_{\rm{Bol}} (L_{\rm{[O III]}, }z)$ [erg/s]', fontsize = 14)

plt.xscale('log')
plt.yscale('log')

plt.xlim(min(o3lbol), max(o3lbol))

# plt.grid(alpha = 0.3)
plt.legend(fontsize = 8, loc = 'upper left', ncols = 2)
plt.tight_layout()

# Save the plot
plt.savefig(f'/Users/vicentearratiacarrasco/Documents/work/g9/etheranalysis/fundamental_plane/out/plots/xlbol_vs_o3lbol.png', dpi = 300)

'''
# Bolometric luminosity calculations
o3lbol = (df['LUMO3']**1.173)*(10**-4.756)
o3lbol = (10**2.466)*(df['LUMO3']**1.033)
o3lbol = (10**2.124)*(df['Z']**1.093)*(df['LUMO3']**0.678)

# Apply different factors based on masks
mask1 = df['Z'] < 0.05
mask2 = (df['Z'] >= 0.05) & (df['Z'] < 0.1)
mask3 = df['Z'] >= 0.1

mask1 = df['LUMO3'] < 1e41
mask2 = (df['LUMO3'] >= 1e41) & (df['LUMO3'] < 1e42)
mask3 = df['LUMO3'] >= 1e42

mask1 = xlbol < 1e40
mask2 = (xlbol >= 1e40) & (xlbol < 1e44)
mask3 = xlbol >= 1e44

o3lbol = df['LUMO3']
o3lbol[mask1] = (o3lbol[mask1]**1.033)*1 # Factor for low luminosity
o3lbol[mask2] = (o3lbol[mask2]**1.033)*1 # Factor for medium luminosity
o3lbol[mask3] = (o3lbol[mask3]**1.033)*1 # Factor for high luminosity

# Plotting of ratio vs various parameters
# Scatter plot without masks and with a colorbar
sc = plt.scatter(x, y, s = 15, c = np.log10(df['Z']), linewidths = 0.1, edgecolors = 'k')
plt.colorbar(sc, label = r'$\log(\rm{Z})$')

# Scatter plot for different morphology types
plt.scatter(x[et], y[et], s = 15, edgecolors = 'k', linewidths = 0.5, label = 'Early-type')
plt.scatter(x[lt], y[lt], s = 15, edgecolors = 'k', linewidths = 0.5, label = 'Late-type')
plt.scatter(x[other_morph], y[other_morph], s = 15, edgecolors = 'k', linewidths = 0.5, label = 'Other')

# Plotting bolometric luminosity comparison between OIII and X-ray
# For different morphology types
plt.scatter(o3lbol[et], xlbol[et], s = 15, edgecolors = 'k', linewidths = 0.5, label = 'Early-type')
plt.scatter(o3lbol[lt], xlbol[lt], s = 15, edgecolors = 'k', linewidths = 0.5, label = 'Late-type')
plt.scatter(o3lbol[other_morph], xlbol[other_morph], s = 15, edgecolors = 'k', linewidths = 0.5, label = 'Other')
'''