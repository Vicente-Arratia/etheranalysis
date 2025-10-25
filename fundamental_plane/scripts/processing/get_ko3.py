import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error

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
df = df[df['LOGO3lEDD'].notna() & df['LOGXlEDD'].notna()]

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

df = df[other_agn]

# Define dependant and independent variables
X = pd.DataFrame({'LOGLUMO3': np.log10(df['LUMO3']), 'LOGZ': np.log10(df['Z'])})
y = np.log10(get_kx(df['LUMX'])*df['LUMX'])

# Create train and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 101)

# Fit linear regression model
model = LinearRegression()
model.fit(X_train, y_train)

# Get regression results
r_squared = model.score(X_test, y_test)

coef_1 = model.coef_[0]
try:
    coef_2 = model.coef_[1]
except IndexError:
    pass
try:
    coef_3 = model.coef_[2]
except IndexError:
    pass

intercept = model.intercept_
mse = mean_squared_error(y_test, model.predict(X_test))
mae = mean_absolute_error(y_test, model.predict(X_test))

# Print results
print(f"\nR² Score: {r_squared:.3f}")
print(f"Coef. 1: {coef_1:.3f}")
if 'coef_2' in locals():
    print(f"Coef. 2: {coef_2:.3f}")
if 'coef_3' in locals():
    print(f"Coef. 3: {coef_3:.3f}")
print(f"Intercept: {intercept:.3f}")
print(f"Mean squared error: {mse:.3f}")
print(f"Root mean squared error: {np.sqrt(mse):.3f}")
print(f"Mean absolute error: {mae:.3f}")
print('Size of total sample:', len(X))
print('Size of train sample:', len(X_train))
print('Size of test sample:', len(X_test), '\n')

'''
# Define dependant and independent variables
X = df['LOGO3lEDD'].values.reshape(-1, 1) # Reshape X to be 2D array (-1, 1)
X = df[['LOGO3lEDD', 'Z']]
X = pd.DataFrame({'LOGO3lEDD': df['LOGO3lEDD'], 'LOGZ': np.log10(df['Z'])})
y = df['LOGXlEDD']

X = np.log10(df['LUMO3']).values.reshape(-1, 1)
'''