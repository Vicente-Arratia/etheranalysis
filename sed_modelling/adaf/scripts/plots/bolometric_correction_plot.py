import os
import numpy as np
import pandas as pd
import astropy.units as u
import matplotlib.pyplot as plt
from astropy.coordinates import SkyCoord

if 'bolometric_correction_plot' not in os.listdir('/home/ether/etheranalysis/sed_modelling/adaf/out'):
    os.mkdir('/home/ether/etheranalysis/sed_modelling/adaf/out/bolometric_correction_plot')

fields = {'x_axis': ['lx', 'lo3', 'lbol'],
          'y_axis': ['lx', 'lo3', 'lbol'],
          'cbar': ['mbh', 'ledd', 'z'],
          'keep': ['all', 'liner', 'qso', 'qsot1', 'sy1', 'sy2', 'blazar', 'rg', 'agn', 'galaxy', 'lowz', 'hiz']}

x_axis = str(input(f"\nX-axis {fields['x_axis']}: "))
while x_axis not in fields['x_axis']:
    x_axis = str(input(f"X-axis {fields['x_axis']}: "))

y_axis = str(input(f"Y-axis {fields['y_axis']}: "))
while y_axis not in fields['y_axis']:
    y_axis = str(input(f"Y-axis {fields['y_axis']}: "))

cbar = str(input(f"Color bar {fields['cbar']}: "))
while cbar not in fields['cbar']:
    cbar = str(input(f"Color bar {fields['cbar']}: "))

ether = pd.read_csv('/home/ether/ethersample/shared-files/ether-fp.csv', float_precision = 'round_trip')
adaf = pd.read_csv('/home/ether/etheranalysis/sed_modelling/adaf/out/template_sed_fit.csv', float_precision = 'round_trip')

ether_coords = SkyCoord(ra = ether['RA'], dec = ether['DEC'], unit = 'deg')
adaf_coords = SkyCoord(ra = adaf['RA'], dec = adaf['DEC'], unit = 'deg')

idx, d2d, d3d = ether_coords.match_to_catalog_sky(adaf_coords)
xmatch_mask = d2d < 1 * u.arcsec
ether = ether[xmatch_mask]
adaf = adaf.iloc[idx[xmatch_mask]].set_index(ether.index)

for keep in fields['keep']:
    try:
        if keep == 'all':
            mask = np.repeat(True, len(ether))
            plot_label = 'All'
        elif keep == 'liner':
            mask = ether['AGNTYPE'] == 5
            plot_label = 'LINER'
        elif keep == 'qso':
            mask = ether['AGNTYPE'] == 6
            plot_label = 'QSO/QSO candidate'
        elif keep == 'qsot1':
            mask = ether['AGNTYPE'] == 9
            plot_label = 'QSO type 1'
        elif keep == 'sy1':
            mask = ether['AGNTYPE'] == 1
            plot_label = 'Seyfert 1'
        elif keep == 'sy2':
            mask = ether['AGNTYPE'] == 2
            plot_label = 'Seyfert 2'
        elif keep == 'blazar':
            mask = (ether['AGNTYPE'] == 3) | (ether['AGNTYPE'] == 4)
            plot_label = 'Blazars'
        elif keep == 'rg':
            mask = ether['AGNTYPE'] == 7
            plot_label = 'Radio galaxy'
        elif keep == 'agn':
            mask = ether['AGNTYPE'] == 8
            plot_label = 'AGN/AGN candidate'
        elif keep == 'galaxy':
            mask = ether['AGNTYPE'] == 12
            plot_label = 'Galaxy'
        elif keep == 'lowz':
            mask = ether['Z'] <= 0.05
            plot_label = r'$z \leq 0.05$'
        elif keep == 'hiz':
            mask = ether['Z'] >= 0.05
            plot_label = r'$z \geq 0.05$'

        if x_axis == 'lx':
            x_data = np.log10(ether['LUMX'])
            x_label = r'$\log(\nu L_{\mathrm{X}})$'
        elif x_axis == 'lo3':
            x_data = np.log10(ether['LUMO3'])
            x_label = r'$\log(\nu L_{\mathrm{OIII}})$'
        elif x_axis == 'lbol':
            x_data = np.log10(adaf['LBOL'])
            x_label = r'$\log(\nu L_{\mathrm{Bol, ADAF}})$'

        if y_axis == 'lx':
            y_data = np.log10(ether['LUMX'])
            y_label = r'$\log(\nu L_{\mathrm{X}})$'
        elif y_axis == 'lo3':
            y_data = np.log10(ether['LUMO3'])
            y_label = r'$\log(\nu L_{\mathrm{OIII}})$'
        elif y_axis == 'lbol':
            y_data = np.log10(adaf['LBOL'])
            y_label = r'$\log(\nu L_{\mathrm{Bol, ADAF}})$'

        if cbar == 'mbh':
            cbar_data = ether['MBH']
            cbar_label = r'$\log(M_{\mathrm{BH}})$'
        elif cbar == 'ledd':
            cbar_data = ether['LOGXlEDD']
            cbar_label = r'$\log(l_{\mathrm{Edd}})$'
        elif cbar == 'z':
            cbar_data = np.log10(ether['Z'])
            cbar_label = r'$\log(z)$'

        alpha = y_data[mask]/x_data[mask]

        fig, ax = plt.subplots()
        sc = ax.scatter(x_data[mask], y_data[mask], c = cbar_data[mask], edgecolors = 'k', linewidths = 0.5, s = 10, label = plot_label, vmin = min(cbar_data), vmax = max(cbar_data))
        ax.plot([34, 49], [34, 49], linestyle = '--', linewidth = 1, c = 'r', label = '1:1')

        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)
        ax.set_xlim(34, 49)
        ax.set_ylim(34, 49)
        ax.text(0.75, 0.05, fr'$\hat{{\alpha}} = {alpha.mean():.2f}\pm{alpha.std():.2f}$', fontsize = 10, transform = ax.transAxes, verticalalignment = 'top')
        ax.text(0.75, 0.1, fr'$N = {len(alpha[alpha.notna()])}$', fontsize = 10, transform = ax.transAxes, verticalalignment = 'top')
        plt.colorbar(sc, label = cbar_label)
        plt.legend(loc = 'upper left', prop = {'size': 10})
        plt.grid(alpha = 0.25)
        plt.tight_layout()
        plt.savefig(f'/home/ether/etheranalysis/sed_modelling/adaf/out/bolometric_correction_plot/{y_axis}_vs_{x_axis}_{cbar}_{keep}.png', dpi = 300)
    except ValueError:
        continue