'''
Obtain NED photometry table for specific target(s).
'''

import os
import pandas as pd
from astroquery.ipac.ned import Ned

# Import data:
data = pd.read_csv('/home/ether/etheranalysis/sed_modelling/adaf/out/tests/comparison_sample.csv')
onames = data['ONAME']

# Manually define list of names:
# onames = ['APLIBRAE',
#           'PGC44259']

for oname in onames:
    if f'{oname.lower()}.csv' in os.listdir('/home/ether/etheranalysis/sed_modelling/adaf/out/queries/ned/photometry/'):
        print(f"\n The file: '{oname.lower()}.csv', already exists in the output storage directory.")
        continue
    else:
        try:
            # Perform query:
            phot_query = Ned.get_table(oname, table = 'photometry', cache = False)
            phot_query = phot_query.to_pandas()

            # Clean photometry table by removing entries without, or negative, flux density data, or emission line fluxes:
            line_mask = (phot_query['Flux Density'] > 0) & (phot_query['NED Units'] == 'Jy') & pd.Series(['Broad-band measurement' in j for j in phot_query['Frequency Mode']], dtype = 'bool')
            phot_query = phot_query[line_mask]
            
            # Save photometry table:
            phot_query.to_csv(f'/home/ether/etheranalysis/sed_modelling/adaf/out/queries/ned/photometry/{oname.lower()}.csv', index = False) # Save to CSV
        except:
            print(f"\nThe object name that you have submitted: '{oname}', is not currently recognized by the NED name interpreter.")
            continue