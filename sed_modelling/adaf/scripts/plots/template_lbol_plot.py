import glob
import numpy as np
import pandas as pd
import multiprocessing
import ETHER_Functions as ether
import matplotlib.pyplot as plt
from concurrent.futures import ProcessPoolExecutor, as_completed

x_axis = str(input('\nX-axis [lx, lo3, ledd]: '))
while x_axis not in ['lx', 'lo3', 'ledd']:
    x_axis = str(input('\nX-axis [lx, lo3, ledd]: '))

cbar = str(input('Color bar [mbh, ledd]: '))
while cbar not in ['mbh', 'ledd']:
    cbar = str(input('Color bar [mbh, ledd]: '))

path = '/home/ether/etheranalysis/sed_modelling/adaf/templates'

templates = glob.glob(f'{path}/*.*.csv')
nu_vec = pd.read_csv(f'{path}/nu_vec.csv', float_precision = 'round_trip')['FREQ']
mdot_vec = np.log10(pd.read_csv(f'{path}/mdot_vec.csv', float_precision = 'round_trip')['MDOT'])
mbh_vec = np.log10(pd.read_csv(f'{path}/mbh_vec.csv', float_precision = 'round_trip')['MBH'])

# Function to process each template file
def process_template(template_path):
    template = pd.read_csv(template_path, float_precision='round_trip')
    mbh = np.log10(float(template_path[len(path) + 5:-4]))  # Extract MBH from filename
    lx = np.log10(template[str(ether.closest_idx(nu_vec, 1e18))])
    lo3 = np.log10(template[str(ether.closest_idx(nu_vec, 5.987e14))])
    lbol_list = []
    for row in template.index[:]:
        sed = template.iloc[[row]].T[row]
        lbol = ether.get_lum_bol(nu_vec, sed.to_numpy() / nu_vec)
        lbol_list.append(lbol)
    return np.log10(lbol_list), mbh, lx, lo3

# Create the plot
fig, ax = plt.subplots()

# Use ProcessPoolExecutor to parallelize the template processing
num_cores = multiprocessing.cpu_count()
with ProcessPoolExecutor(max_workers = num_cores) as executor:
    futures = [executor.submit(process_template, template) for template in templates]

    for future in as_completed(futures):
        lbol_list, mbh, lx, lo3 = future.result()
        
        if x_axis == 'lx':
            x_data = lx
            x_label = r'$\log(\nu L_{\mathrm{X}})$'
        elif x_axis == 'lo3':
            x_data = lo3
            x_label = r'$\log(\nu L_{\mathrm{OIII}})$'
        elif x_axis == 'ledd':
            x_data = mdot_vec
            x_label = r'$\log(l_{\mathrm{Edd}})$'

        if cbar == 'mbh':
            sc = ax.scatter(x_data, lbol_list, s = 0.1, c = np.repeat(mbh, len(mdot_vec)),
                            vmin = min(mbh_vec), vmax = max(mbh_vec))
        elif cbar == 'ledd':
            sc = ax.scatter(x_data, lbol_list, s = 0.1, c = mdot_vec)
        

# Finalize the plot
ax.plot(x_data.to_numpy(), x_data.to_numpy(), c = 'r', label = '1:1')
ax.set_xlabel(x_label)
ax.set_ylabel(r'$\log(\nu L_{\mathrm{Bol}})$')
if cbar == 'mbh':
    plt.colorbar(sc, label = r'$\log(M_{\mathrm{BH}})$')
elif cbar == 'ledd':
    plt.colorbar(sc, label = r'$\log(l_{\mathrm{Edd}})$')
plt.legend(loc = 'upper left', prop = {'size': 10})
plt.tight_layout()
plt.grid(alpha = 0.25)
plt.savefig(f'/home/ether/etheranalysis/sed_modelling/adaf/out/template_lbol_vs_{x_axis}_{cbar}.png', dpi = 300)