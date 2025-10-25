import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import ETHER_Functions as ether

nu_vec = pd.read_csv('/Users/vicentearratiacarrasco/Documents/tesis/sed_modelling/adaf/templates/nu_vec.csv', float_precision = 'round_trip')['FREQ']
cs = pd.read_csv('/Users/vicentearratiacarrasco/Documents/work/g9/etheranalysis/sed_modelling/adaf/out/tests/comparison_sample.csv', float_precision = 'round_trip')
cs_fit = pd.read_csv('/Users/vicentearratiacarrasco/Documents/work/g9/etheranalysis/sed_modelling/adaf/out/sed_fit/comparison_sample_fit.csv', float_precision = 'round_trip')

radio_freq = 230  # GHz

for x_axis in ['mbh', 'mdot']:
    mbh = 10**cs['MBH'].values
    # Select input Eddington ratio array to use with Pesce's model
    for mdot, mdot_type, title_label in zip(
                    [cs['LOGXlEDD'].values, # Uses X-ray derived Eddington ratio wtih bolometric correction applied.
                    np.log10(cs_fit['MDOT'].values), # Uses the best-fit to hard x-ray luminosity mass accretion rate from the SED fitting from Pesce.
                    np.log10(pd.Series([0.1, 0.02, 0.27, 0.05, 0.006, 0.01, 0.005, 0.007, 0.003, 0.09, 3.5e-3, 1.56e-3, 3.5e-4, 1.22e-3, 0.09, 0.06, 0.02, 0.003, 0.002, 0.0005, 0.005])), # Uses thermal mdot from Bidisha's simulations.
                    np.log10(pd.Series([0.02, 0.009, 0.09, 0.03, 0.005, 0.005, 0.005, 0.007, 0.002, 0.08, 3.5e-3, 1.56e-3, 3.5e-4, 1.22e-3, 0.07, 0.02, 0.009, 0.002, 0.002, 0.0005, 0.005])), # Uses non-thermal mdot from Bidisha's simulations.
                    np.log10(pd.Series([3.13e-2, 3.5e-3, 4.73e-2, 1.56e-2, 1.05e-3, 5.51e-3, 8.75e-3, 1.22e-3, 9.39e-4, 2.82e-2, 3.5e-3, 1.56e-3, 3.5e-4, 1.22e-3, 0.09, 0.06, 0.02, 0.003, 0.002, 0.0005, 0.005])), # Bidisha's thermal mdot at 30 Rg.
                    np.log10(pd.Series([6.26e-3, 1.57e-3, 2.82e-2, 5.25e-3, 8.75e-4, 2.8e-3, 8.75e-3, 1.22e-3, 6.26e-4, 1.4e-2, 3.5e-3, 1.56e-3, 3.5e-4, 1.22e-3, 0.07, 0.02, 0.009, 0.002, 0.002, 0.0005, 0.005]))], # Bidisha's non-thermal mdot at 30 Rg.
                    ['bolcorr',
                     'pesce',
                     't',
                     'nt',
                     't30',
                     'nt30'],
                    [r'$(l_{\rm{Edd}} = K_{\rm{X}}L_{\rm{X}}/L_{\rm{Edd}})$',
                     r'(Pesce best-fit $l_{\rm{Edd}}$)',
                     r'(Thermal $l_{\rm{Edd}})$',
                     r'(Non-thermal $l_{\rm{Edd}})$',
                     r'(Thermal $l_{\rm{Edd}}$ at 30 $R_{\rm{g}})$',
                     r'(Non-thermal $l_{\rm{Edd}}$ at 30 $R_{\rm{g}})$']
                    ):

        lum_true = cs[f'LUM{radio_freq}']
        lum_pesce = []
        lum_bidisha_t = []
        lum_bidisha_nt = []

        for source_idx in cs.index[:]:
            name = cs['ONAME'][source_idx]
            
            Lnu, nu_p, Te0, Lnu_synch, Lnu_compt, Lnu_brems = ether.SED(nu_vec, mbh[source_idx], 10**mdot[source_idx], verbose_return = True, s = 0.3)
            nulnu = nu_vec*Lnu
            lum_pesce.append(nulnu[ether.closest_idx(nu_vec, radio_freq*1e9*(1+cs['Z'][source_idx]))])
            
            fig, ax = plt.subplots(figsize = (6, 6))
            ax.plot(np.log10(nu_vec), np.log10(nulnu), c = 'k', label = r'ADAF (Thermal, Pesce)')

            try:
                sim_data_t = pd.read_csv(fr'/Users/vicentearratiacarrasco/Documents/work/g9/etheranalysis/sed_modelling/adaf/data/comparison_sample/spect{name}.dat', header = None, sep = r'\s{2,}', engine = 'python')
                sim_data_t_freq = 10**sim_data_t[0].values
                sim_data_t_lum = 10**sim_data_t[1].values
                lum_bidisha_t.append(sim_data_t_lum[ether.closest_idx(sim_data_t_freq, radio_freq*1e9*(1+cs['Z'][source_idx]))])
                ax.plot(np.log10(sim_data_t_freq), np.log10(sim_data_t_lum), c = 'orange', label = r'ADAF (Thermal, Bandyopadhyay)', marker = 'o', markersize = 3, linestyle = '--')
            except FileNotFoundError:
                lum_bidisha_t.append(np.nan)

            try:
                sim_data_nt = pd.read_csv(fr'/Users/vicentearratiacarrasco/Documents/work/g9/etheranalysis/sed_modelling/adaf/data/comparison_sample/specnt{name}.dat', header = None, sep = r'\s{2,}', engine = 'python')
                sim_data_nt_freq = 10**sim_data_nt[0].values
                sim_data_nt_lum = 10**sim_data_nt[1].values
                lum_bidisha_nt.append(sim_data_nt_lum[ether.closest_idx(sim_data_nt_freq, radio_freq*1e9*(1+cs['Z'][source_idx]))])
                ax.plot(np.log10(sim_data_nt_freq), np.log10(sim_data_nt_lum), c = 'green', label = r'ADAF (Thermal+Non-thermal, Bandyopadhyay)', markersize = 3, linestyle = '-.')
            except FileNotFoundError:
                lum_bidisha_nt.append(np.nan)

            for freq in ether.freqvec+['X']:
                res = cs[f'RES{freq}'][source_idx] if freq != 'X' else cs['RESXRAY'][source_idx]
                x = np.log10(freq*1e9) if freq != 'X' else np.log10(cs['FREQXRAY'][source_idx])
                y = np.log10(cs[f'LUM{freq}'][source_idx])
                ylo = abs(y - np.log10(cs[f'LUM{freq}LO'][source_idx]))
                yhi = abs(y - np.log10(cs[f'LUM{freq}HI'][source_idx]))

                ax.errorbar(x, y, yerr = np.array([[ylo], [yhi]]), fmt = 's', color = 'tab:blue', label = 'Data' if freq == ether.freqvec[0] else '', capsize = 2)

            ax.set_xlabel(fr'$\log(\nu)$ [Hz]', fontsize = 12)
            ax.set_ylabel(fr'$\log(\nu L_{{\nu}})$ [erg/s]', fontsize = 12)
            
            ax.text(
                0.02, 0.97,                  # X, Y position in axis coordinates
                fr'{name}',         # Your title string
                transform=ax.transAxes,      # Position relative to axes
                fontsize=12,
                va='top', ha='left',         # Align top-left
            )

            # Dynamically set y-limits based on the data
            yvals = []
            # Add model data
            yvals.extend(np.log10(nulnu))

            # Add thermal sim
            yvals.extend(np.log10(sim_data_t_lum))

            # Add non-thermal sim if available
            try:
                yvals.extend(np.log10(sim_data_nt_lum))
            except NameError:
                pass

            # Add observational data points
            for freq in ether.freqvec+['X']:
                try:
                    lum = cs[f'LUM{freq}'][source_idx]
                    if np.isfinite(lum) and lum > 0:
                        yvals.append(np.log10(lum))
                except KeyError:
                    continue

            ymax = max(yvals)
            ax.set_ylim(min(np.log10(sim_data_t_lum)) - 0.5, ymax + 0.5)
            ax.set_xlim(7.5, 20.5)

            ax.legend(loc = 'lower right', prop = {'size': 7})
            ax.set_aspect('equal', adjustable = 'box')
            fig.tight_layout()
            
            # Save SED figure. Select one of the following options according to the Eddington ratio used:
            plt.savefig(f'/Users/vicentearratiacarrasco/Documents/work/g9/etheranalysis/sed_modelling/adaf/out/plots/comparison_sample_sed/comparison_sample_sed_{name}_{mdot_type}.png', dpi = 300)
            plt.close()

        # Plot luminosity ratios
        fig, ax = plt.subplots(figsize = (6, 6))

        ratio_tp = np.log10(lum_true/lum_pesce)
        ratio_tbt = np.log10(lum_true/lum_bidisha_t)
        ratio_tbnt = np.log10(lum_true/lum_bidisha_nt)
        
        if x_axis == 'mbh':
            f = np.log10(mbh) - 9
            ax.scatter(np.log10(mbh), ratio_tp + f , marker = '^', c = 'k', label = "Pesce (Thermal)" if name == cs['ONAME'][len(cs['ONAME']) - 1] else '')
            # ax.scatter(np.log10(mbh), ratio_tp, marker = '^', c = 'k', label = "Pesce (Thermal)" if name == cs['ONAME'][len(cs['ONAME']) - 1] else '')
            ax.scatter(np.log10(mbh), ratio_tbt, marker = '^', c = 'orange', label = "Bandyopadhyay (Thermal)" if name == cs['ONAME'][len(cs['ONAME']) - 1] else '')
            ax.scatter(np.log10(mbh), ratio_tbnt, marker = '^', c = 'g', label = "Bandyopadhyay (Thermal+Non-thermal)" if name == cs['ONAME'][len(cs['ONAME']) - 1] else '')
            for idx in cs.index:
                ax.text(np.log10(mbh[idx]), ratio_tp[idx] + f[idx], cs['ONAME'][idx], fontsize = 8, ha = 'right', va = 'bottom')
                # ax.text(np.log10(mbh[idx]), ratio_tp[idx], cs['ONAME'][idx], fontsize = 8, ha = 'right', va = 'bottom')
            ax.set_xlabel(r'$\log(M_{\rm{BH}}/M_{\odot})$', fontsize = 12)
        else:
            ax.scatter(mdot, ratio_tp, marker = '^', c = 'k', label = "Pesce (Thermal)" if name == cs['ONAME'][len(cs['ONAME']) - 1] else '')
            ax.scatter(mdot, ratio_tbt, marker = '^', c = 'orange', label = "Bandyopadhyay (Thermal)" if name == cs['ONAME'][len(cs['ONAME']) - 1] else '')
            ax.scatter(mdot, ratio_tbnt, marker = '^', c = 'g', label = "Bandyopadhyay (Thermal+Non-thermal)" if name == cs['ONAME'][len(cs['ONAME']) - 1] else '')
            for idx in cs.index:
                ax.text(mdot[idx], ratio_tp[idx], cs['ONAME'][idx], fontsize = 8, ha = 'right', va = 'bottom')
            ax.set_xlabel(r'$\log(l_{\rm{Edd}})$', fontsize = 12)
        ax.axhline(0, color = 'grey', linestyle = '--', label = '1:1 ratio')

        # ax.set_ylim(-5, 5)
        ax.set_ylabel(r'$\log(S_{\rm{obs}}/S_{\rm{sim, ADAF}})$', fontsize = 12)
        # ax.set_title(f'Observed to simulated flux ratio at {radio_freq} GHz {title_label}', fontsize = 10)
        ax.legend(loc = 'best', prop = {'size': 10})
        fig.tight_layout()

        plt.savefig(f'/Users/vicentearratiacarrasco/Documents/work/g9/etheranalysis/sed_modelling/adaf/out/plots/comparison_sample_sed/comparison_sample_flux_ratio_{mdot_type}_{x_axis}.png', dpi = 300)
