'''
Monte Carlo ADAF SED template fit
'''
import os
import numpy as np
import pandas as pd
from tqdm import tqdm
import multiprocessing
import astropy.units as u
import ETHER_Functions as ether
from astropy.coordinates import SkyCoord
from concurrent.futures import ProcessPoolExecutor

# Read master:
master = pd.read_csv('/home/ether/etheranalysis/fundamental_plane/out/sample/ether_fp.csv', float_precision = 'round_trip')
master = master[master['ONAME'].str.contains('3C37.11|0402+379|NGC7674|MRK533|J0405+3803', na = False)]

# Read in black hole mass, Eddington ratio and SED frequency range vectors:
mbh_vec = pd.read_csv('/home/ether/etheranalysis/sed_modelling/adaf/templates/mbh_vec.csv', float_precision = 'round_trip')['MBH']
mdot_vec = pd.read_csv('/home/ether/etheranalysis/sed_modelling/adaf/templates/mdot_vec.csv', float_precision = 'round_trip')['MDOT']
nu_vec = pd.read_csv('/home/ether/etheranalysis/sed_modelling/adaf/templates/nu_vec.csv', float_precision = 'round_trip')['FREQ']

# Define amount of values in the Gaussian distributions:
gauss_length = 1000

q = 1/1

for source in master.index:
    for comp in [1, 2]:
        master.loc[source+comp, 'ONAME'] = master['ONAME'][source]+f'-C{comp}'
        master.loc[source+comp, 'RA'] = master['RA'][source]
        master.loc[source+comp, 'DEC'] = master['DEC'][source]
        master.loc[source+comp, 'Z'] = master['Z'][source]
        master.loc[source+comp, 'LUMDIST'] = master['LUMDIST'][source]
        master.loc[source+comp, 'FREQXRAY'] = master['FREQXRAY'][source]
        if comp == 1:        
            master.loc[source+comp, 'MBH'] = np.log10((10**master['MBH'][source])/(q+1))
            master.loc[source+comp, 'MBHLO'] = np.log10((10**master['MBHLO'][source])/(q+1))
            master.loc[source+comp, 'MBHHI'] = np.log10((10**master['MBHHI'][source])/(q+1))

            master.loc[source+comp, 'LUMX'] = master['LUMX'][source]/(q+1)
            master.loc[source+comp, 'LUMXLO'] = master['LUMXLO'][source]/(q+1)
            master.loc[source+comp, 'LUMXHI'] = master['LUMXHI'][source]/(q+1)
        else:
            master.loc[source+comp, 'MBH'] = np.log10(10**master['MBH'][source] - 10**master['MBH'][source+1])
            master.loc[source+comp, 'MBHLO'] = np.log10(10**master['MBHLO'][source] - 10**master['MBHLO'][source+1])
            master.loc[source+comp, 'MBHHI'] = np.log10(10**master['MBHHI'][source] - 10**master['MBHHI'][source+1])

            master.loc[source+comp, 'LUMX'] = master['LUMX'][source] - master['LUMX'][source+1]
            master.loc[source+comp, 'LUMXLO'] = master['LUMXLO'][source] - master['LUMXHI'][source+1]
            master.loc[source+comp, 'LUMXHI'] =master['LUMXLO'][source] - master['LUMXHI'][source+1]

# Function to process a single source
output = pd.DataFrame()
def process_source(i):

    # Define source main parameters:
    lumx = master['LUMX'][i]  # X-ray luminosity
    lumxlo = master['LUMXLO'][i]  # X-ray luminosity lower limit
    lumxhi = master['LUMXHI'][i]  # X-ray luminosity upper limit
    
    mbh = 10**master['MBH'][i]  # Measured black hole mass in solar masses
    mbhlo = 10**master['MBHLO'][i]  # Measured black hole mass lower limit
    mbhhi = 10**master['MBHHI'][i]  # Measured black hole mass upper limit

    # Define gaussians for black hole mass:
    mbhlo_gauss = np.random.normal(mbh, abs(mbh - mbhlo), gauss_length)  # Lower half of final mbh gaussian distribution
    mbhhi_gauss = np.random.normal(mbh, abs(mbh - mbhhi), gauss_length)  # Upper half of final mbh gaussian distribution
    mbh_gauss = np.array([val for pair in zip(mbhlo_gauss[:int(gauss_length/2)], mbhhi_gauss[int(gauss_length/2):]) for val in pair])  # Interleaves the two random gaussians
    mbh_gauss[mbh_gauss < 0] = np.nan
    
    # Define gaussians for X-ray luminosity:
    lumxlo_gauss = np.random.normal(lumx, abs(lumx - lumxlo), gauss_length)  # Lower half of final X-ray Luminosity gaussian distribution
    lumxhi_gauss = np.random.normal(lumx, abs(lumx - lumxhi), gauss_length)  # Upper half of final X-ray Luminosity gaussian distribution
    lumx_gauss = np.array([val for pair in zip(lumxlo_gauss[:int(gauss_length/2)], lumxhi_gauss[int(gauss_length/2):]) for val in pair])  # Interleaves the two random gaussians
    lumx_gauss[lumx_gauss < 0] = np.nan

    # Define DataFrame with paired black hole mass and x-ray luminosity values, together with structure to save MC results:
    gauss_pairs = pd.DataFrame({'MBH': np.sort(mbh_gauss), 'LUMX': lumx_gauss})
    gauss_pairs = gauss_pairs[gauss_pairs['MBH'].notna() & gauss_pairs['LUMX'].notna()]
    mc_results = pd.DataFrame()

    # Observed-frame to rest-frame frequency conversions:
    rf_freq = {}
    for keyfreq in ether.freqvec + ['XRAY']:
        if keyfreq == 'XRAY':
            rf_freq[f'{keyfreq}'] = master['FREQXRAY'][i] * (1 + master['Z'][i])  # K-Correction
            rf_freq[f'{keyfreq}_mt_idx'] = ether.closest_idx(nu_vec, rf_freq[f'{keyfreq}'])  # Finds the index value of the closest frequency to the rest-frame frequency in the main nu vector
        else:
            rf_freq[f'{keyfreq}'] = keyfreq * 1e9 * (1 + master['Z'][i])
            rf_freq[f'{keyfreq}_mt_idx'] = ether.closest_idx(nu_vec, rf_freq[f'{keyfreq}'])

    # Iteration over pair of black hole mass and x-ray luminosity values:
    for j in gauss_pairs.index:
        # Save time by skipping already read file:
        template_mbh = ether.closest_idx(mbh_vec, gauss_pairs['MBH'][j])
        if j == gauss_pairs.index[0]:  # For the first pair of values
            mbh_template_label = mbh_vec[template_mbh]  # Find the MBH value of the closest template
            lup_table = pd.read_csv(f'/home/ether/etheranalysis/sed_modelling/adaf/templates/mbh_{mbh_template_label}.csv')  # Read the closest look up table
        else:  # For the remaining pairs
            if mbh_template_label == mbh_vec[template_mbh]:  # If the current template MBH value is the same as before, then use the previous template
                pass
            else:  # If not then read the new look up table
                mbh_template_label = mbh_vec[template_mbh]  # Replace the look up table MBH label with the new one
                lup_table = pd.read_csv(f'/home/ether/etheranalysis/sed_modelling/adaf/templates/mbh_{mbh_template_label}.csv')  # Read the closest look up table

        lup_table_xcol = lup_table[str(rf_freq['XRAY_mt_idx'])]  # Find the column corresponding to the rest-frame X-ray frequency
        lup_table_sline_idx = ether.closest_idx(lup_table_xcol, gauss_pairs['LUMX'][j])  # Find the index of the line closest to the measured X-ray Luminosity
        lup_table_sed = lup_table.iloc[[lup_table_sline_idx]]  # Finds the best-fit SED row for the source

        # Add resulting values to mc_results DataFrame:
        mc_results.loc[len(mc_results), 'LBOL'] = ether.get_lum_bol(nu_vec, lup_table_sed.T[lup_table_sline_idx].to_numpy() / nu_vec)  # Bolometric luminosity of best-fit SED
        mc_results.loc[len(mc_results), 'MDOT'] = mdot_vec.iloc[lup_table_sline_idx]  # Best-fit Eddington ratio value
        for keyfreq in ether.freqvec:
            mc_results.loc[len(mc_results) - 1, f'FLUX{keyfreq}'] = ether.nulnu_to_snu(lup_table_sed[str(rf_freq[f"{keyfreq}_mt_idx"])].values[0], master['LUMDIST'][i], keyfreq * 1e9)

    # Create a result dictionary to store values
    result = {
        'ONAME': master['ONAME'][i],
        'RA': master['RA'][i],
        'DEC': master['DEC'][i],
    }
    
    # Fill result dictionary with final values:
    for k in mc_results.keys():
        result[k] = mc_results[k].median()  # Actual value
        result[f'{k}LO'] = np.sqrt(np.mean((mc_results[k][mc_results[k] < mc_results[k].median()]) ** 2))  # Lower limit. RMS of the first half of the sorted column
        result[f'{k}HI'] = np.sqrt(np.mean((mc_results[k][mc_results[k] > mc_results[k].median()]) ** 2))  # Upper limit. RMS of the upper half of the sorted column

    return result

# Get the number of available CPU cores
num_cores = multiprocessing.cpu_count()

# Use ProcessPoolExecutor to process sources in parallel with all available CPU cores
with ProcessPoolExecutor(max_workers = num_cores) as executor:
    results = list(tqdm(executor.map(process_source, master.index), total = len(master.index)))

# Convert results back to DataFrame and save
output = pd.concat([output, pd.DataFrame(results)])
output.to_csv('/home/ether/etheranalysis/sed_modelling/adaf/out/sed_fit/template_sed_fit_binary.csv', index=False)

'''
Notes
-----

    Calculate mass (or flux) for each component from a mass ratio assumption:
        
        q = 1/1 # Ratio

        m1 = (10**master['MBH'])/(q+1) # Mass of the primary component
        m2 = (10**master['MBH']) - m1 # Mass of the secondary component

        f1 = master['FLUXXRAY']/(q+1) # Flux of the primary component
        f2 = master['FLUXXRAY'] - f1 # Flux of the secondary componen

        lx1 = ether.snu_to_nulnu(f1, master['LUMDIST'], master['FREQXRAY'])
        lx2 = ether.snu_to_nulnu(f2, master['LUMDIST'], master['FREQXRAY'])
'''