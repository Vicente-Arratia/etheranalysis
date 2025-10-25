'''
Get sample of best objects to perform flux comparisons between results from Pesce's ADAF model and the 1D integration ADAF SED model of Bidisha.

Sample covers:
- Range of black hole masses
- Chandra X-ray flux (i.e. RESXRAY = 1).
- Good frequency coverage in radio (at least a cm- and mm-wave radio flux detection).
- No detected radio jets (i.e., wasn't matched to our list of catalogues of sources with known radio jets).
- Must be nearby (i.e. Z <= 0.05, although we could try with both a low and high redshift sample).
'''

import pandas as pd

data = pd.read_csv('/Users/vicentearratiacarrasco/Documents/work/g9/etheranalysis/fundamental_plane/out/sample/ether_fp.csv')
add = data[data['ONAME'].isin([ # Add specific sources of interest
                                'CenA',
                                'NGC3998',
                                'M104',
                                'NGC4278',
                                'M84',
                                'NAMEA496CD']
                               )]
data = data[(data['MBHQUALITY'] <= 6) & (data['FLUXXRAYLIM'] == 0) & (data['FLUX230LIM'] == 0)]

nojet = data['JETPUB'].isna()
chandra = data['RESXRAY'] == 1
radio = data['FLUXCM'].notna() & data['FLUXMM'].notna()
local = data['Z'] <= 0.05

silver = data[nojet & chandra & radio & local].copy()

# Find objects with most complete radio coverage
silver.loc[:, 'FLUXNUM'] = float('nan')

for i in silver.index:
    count = 0
    for freq in [1, 2, 5, 8, 15, 23, 43, 86, 230, 345]:
        if silver.loc[i, f'FLUX{freq}LIM'] == 0:
            count += 1
    silver.loc[i, 'FLUXNUM'] = count

# Pick best objects
gold_idx = []
silver['bins'] = pd.cut(silver['MBH'], bins = 30)
for ubin in silver['bins'].unique():
    mask = silver['bins'] == ubin
    gold_idx.append(silver[mask]['FLUXNUM'].idxmax())

gold = silver.loc[gold_idx]
pd.concat([gold, add]).to_csv('/Users/vicentearratiacarrasco/Documents/work/g9/etheranalysis/sed_modelling/adaf/out/tests/comparison_sample.csv', index = False)