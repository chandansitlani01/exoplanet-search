import numpy as np
import plotly.express as px
import astropy.units as u
import matplotlib.pyplot as plt
import os
from scipy.signal import find_peaks, savgol_filter
import logging

RADIUS_OF_SUN = 696340
RADIUS_OF_JUPITER = 69911
RADIUS_OF_EARTH = 6378
RADIUS_OF_STAR = 0.4996 * RADIUS_OF_SUN

def make_dirs(planet_id, uuid):
    os.makedirs("data", exist_ok = True)
    os.makedirs("data/" + uuid, exist_ok = True)
    os.makedirs("data/" + uuid + "/" + planet_id, exist_ok = True)

def get_radius(flux, radius_of_star):
    #print(flux)
    delta = 1 - flux
    radius = radius_of_star * RADIUS_OF_SUN * np.sqrt(np.abs(delta))
    radius /= RADIUS_OF_EARTH
    return radius

def get_planets(lc, num_iterations = 3, r_star = 1, radius_percentile = 6):

    periods = []
    times = []
    durations = []
    radius = []
    all_folded_lc = []
    figs = {}
    
    for i in range(num_iterations):
        periodogram = lc.to_periodogram(method = "bls", period = np.arange(2, 20, 0.001))
        planet_period = periodogram.period_at_max_power
        planet_t0 = periodogram.transit_time_at_max_power
        planet_dur = periodogram.duration_at_max_power
        logging.info(f"Max power frequency details :  {planet_period}, {planet_t0}, {planet_dur}")

        figs[i] = []
        
        periods.append(planet_period)
        times.append(planet_t0)
        durations.append(planet_dur)

        ax = lc.fold(period=planet_period, epoch_time=planet_t0).scatter(color = "red", alpha = 0.1)
        folded_lc_binned = lc.fold(planet_period, planet_t0)
        folded_lc_binned.scatter(ax = ax, color = 'blue', alpha = 0.9, label = 'binned')
        ax.axvline(0, color = 'orange', zorder = -1)
        ax.set_xlim(-1, 1)
        #ax.title("Folded Light Curve")
        figs[i].append({"name" : "folded_lc", "figure" : ax.figure})

        all_folded_lc.append(folded_lc_binned)

        folded_lc = folded_lc_binned
        folded_lc["flux"] = savgol_filter(folded_lc["flux"], window_length=20, polyorder=3)

        ax = folded_lc.scatter(color = "red")
        ax.axvline(0, color = 'orange', zorder = -1)
        ax.set_xlim(-1, 1)

        figs[i].append({"name" : "folded_lc_filtered", "figure" : ax.figure})
        #plt.show()
        planet_mask = periodogram.get_transit_mask(period=planet_period,
                                         transit_time=planet_t0,
                                         duration=planet_dur)
        
        min_flux = np.percentile(lc[planet_mask]["flux"], radius_percentile)
        rad = get_radius(min_flux, r_star)
        radius.append(rad)

        #print("Radius : ", rad)
        masked_lc = lc[planet_mask]
        ax2 = masked_lc.scatter(color = "red")
        lc = lc[~planet_mask]
        lc.scatter(ax=ax2, color = "yellow")
        #ax.title("Masked Light Curve")
        figs[i].append({"name" : "masked_lc", "figure" : ax2.figure})
        #plt.show()

        #print("\n\n")

    return periods, times, durations, radius, figs, all_folded_lc