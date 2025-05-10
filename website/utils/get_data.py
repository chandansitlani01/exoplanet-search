import pandas as pd
import os
import numpy as np
import logging
import matplotlib.pyplot as plt
import json
from astropy.time import Time
from lightkurve import search_lightcurve, search_targetpixelfile
import lightkurve as lk

from utils.utils import get_planets

def get_planet_data(planet_id, author = "TESS-SPOC", year = 2020, sector = None, data_dir = None):
    if sector == None:
        search_result = search_lightcurve(planet_id, author = author)
    else:
        search_result = search_lightcurve(planet_id, author = author, sector = sector)
    
    if len(search_result) == 0:
        return []
    search_result = search_result[np.where(search_result.table["year"] >= 2020)]

    if data_dir == None:
        logging.error("Please define data directory while calling download data")

    logging.info(f"Found {len(search_result)} light curves for {planet_id}, sector {sector} and year {year}")

    data = search_result.download_all()

    logging.info(f"Downloaded {len(search_result)} light curves for planet {planet_id}")

    for i in range(len(search_result)):
        lc = search_result[i].download()
        logging.info(f"Downloaded light curve for mission {search_result[i].mission[0]}")
        logging.info(f"Light Curve {i} has {len(lc)} data before cleaning")
        lc = lc.flatten().remove_outliers()
        logging.info(f"Light Curve {i} has {len(lc)} data after cleaning")

        data_dir_lc = data_dir + "/" + search_result[i].mission[0] + "_" + str(search_result[i].year[0]) + "/"
        os.makedirs(data_dir_lc, exist_ok = True)
        logging.info(f"Created directory {data_dir_lc} for planet {planet_id}")
        lc.to_csv(data_dir_lc + "lc.csv", overwrite = True)
        lc.to_fits(path=data_dir_lc + "lc.fits", overwrite=True)
        lc_plot = lc.scatter(color = "red")
        lc_plot.set_title(f"LC for {planet_id} - {search_result[i].mission[0]} - {search_result[i].year[0]}")
        plt.savefig(data_dir_lc + "lc.png")
        d = {}
        print(search_result)
        d["id"] = planet_id
        d["mission"] = search_result[i].mission[0]
        d["author"] = author
        d["sector"] = sector
        d["exp_time"] = search_result[i].exptime[0].value.astype(np.float64)
        d["year"] = search_result[i].year[0].astype(np.float64)
        with open(data_dir_lc + "data.json", "w") as f:
            json.dump(d, f)
        plt.close("all")

    return search_result

def process_planet_data(planet_id, candidates = 3, r_star = 1, radius_percentile = 6, data_dir = None):
    for lc_dir in os.listdir(data_dir):
        lc = lk.read(data_dir + "/" + lc_dir + "/lc.fits")
        periods, times, durations, radius, figs, all_folded_lc = get_planets(lc, num_iterations = candidates, r_star = r_star, radius_percentile = radius_percentile)
        for i in range(candidates):
            candidate_dir = data_dir + "/" + lc_dir + "/raw_data/candidate" + str(i) + "_" + str(round(periods[i], 3)) + "/"
            os.makedirs(candidate_dir, exist_ok = True)
            planet_data = {}
            #print(type(periods[i].value), type(times[i].value), type(durations[i].value), type(radius[i].value))
            planet_data["period"] = round(periods[i].value, 3)
            planet_data["epoch_time"] = float(times[i].value)
            planet_data["duration"] = durations[i].value
            planet_data["radius"] = radius[i].value.astype(np.float64)
            with open(candidate_dir + "/planet_data.json", "w") as f:
                json.dump(planet_data, f)
            all_folded_lc[i].to_csv(candidate_dir + "folded_lc.csv", overwrite = True)
            for f in figs[i]:
                name = f["name"]
                figure = f["figure"]
                figure.suptitle(f"{name} for {planet_id} - {lc_dir} - candidate {i} - period {round(periods[i], 3)}")
                figure.savefig(candidate_dir + f"{name}.png")
                plt.close("all")
            plt.close("all")
        logging.info(f"Processed data for {planet_id} - {lc_dir} - candidates {candidates}")
    return 1

def plot_pixel_level_LC(tpf, transit_time, ql = False):
    
    transit_list = [transit_time]
    t_list = [tpf.time.value]
    tpf_list = [tpf.flux.value]
    bkg_list = [np.nanmean(tpf.flux.value,axis = 0)]
    arrshape_list = [tpf.flux.shape]

    # loop through the transits and make plot for each ( only the first is currently displayed in the pdf report)
    for idx, X1_original in enumerate(tpf_list):

        bkg = np.flip(bkg_list[idx], axis = 0)
        arrshape = arrshape_list[idx]
        peak = transit_list[idx]
        tpf = tpf_list[idx]
        
        s = X1_original.shape
        X1 = X1_original.reshape(s[0],s[1]*s[2])
        
        T0 = transit_list[idx] # the time of the transit-like event
        t = t_list[idx] # the time array

        intr = abs(T0-t) < 0.25  # create a mask of the in transit times
        oot = (abs(T0-t) < 0.5) * (abs(T0-t) < 0.3)  # create a mask of the out of transit times
        

        fig, ax = plt.subplots(arrshape[1], arrshape[2], sharex = True, sharey = False, gridspec_kw={'hspace': 0 ,'wspace': 0}, figsize=(5.5,5.5))

        plt.tight_layout()

        # see if the backrgound of this plot can be the average pixel flux (if there are too many nans this will fail and the background will just be black which is also okay)
        try:
            color = plt.cm.viridis(np.linspace(0, 1,int(np.nanmax(bkg))-int(np.nanmin(bkg))+1))
            simplebkg = False
        except:
            simplebkg = True

        for i in range(0,arrshape[1]):
            ii = arrshape[1]-1-i # we want to plot this such that the pixels increase from left to right and bottom to top

            for j in range(0,arrshape[2]):

                apmask = np.zeros(arrshape[1:], dtype=np.int32)
                apmask[i,j] = 1
                apmask = apmask.astype(bool)
                
                flux = X1[:,apmask.flatten()].sum(axis=1)

                m = np.nanmedian(flux[oot])

                normalizedflux = flux/m

                # bin the data
                f1 = normalizedflux
                time = t


                binfac = 7

                N       = len(time)
                n       = int(np.floor(N/binfac)*binfac)
                X       = np.zeros((2,n))
                X[0,:]  = time[:n]
                X[1,:]  = f1[:n]
                Xb      = rebin(X, (2,int(n/binfac)))

                # binned data
                time_binned    =    np.array(Xb[0])
                flux_binned    =   np.array(Xb[1])

                
                # create a mask that only looks at the times cut around the transit-event
                timemask = (time_binned < peak+2) & (time_binned > peak-2)

                time_binned = time_binned[timemask]
                flux_binned = flux_binned[timemask]

                # ----------
                # fit a spline to the cut-out of each pixel LC in order to flatten it
                p = np.poly1d(np.polyfit(time_binned, flux_binned, 3))
                flux_binned = flux_binned/p(time_binned)
                # ----------

                intr = abs(peak-time_binned) < 0.1

                if simplebkg == True:
                    ax[ii, j].set_facecolor(color = 'k')
                    linecolor = 'w'
                    transitcolor = 'gold'
                else:
                    ax[ii, j].set_facecolor(color = color[int(bkg[ii,j])-int(np.nanmin(bkg))])

                    if int(bkg[ii,j])-abs(int(np.nanmin(bkg))) > ((np.nanmax(bkg))-abs(int(np.nanmin(bkg))))/2:
                        linecolor = 'k'
                        transitcolor = 'orangered'
                    else:
                        linecolor = 'w'
                        transitcolor = 'gold'


                ax[ii, j].plot(time_binned,flux_binned, color = linecolor, marker = '.', markersize=1, lw = 0)
                ax[ii, j].plot(time_binned[intr],flux_binned[intr], color = transitcolor, marker = '.', markersize=1, lw = 0)

                # get rid of ticks and ticklabels
                ax[ii,j].set_yticklabels([])
                ax[ii,j].set_xticklabels([])
                ax[ii,j].set_xticks([])
                ax[ii,j].set_yticks([])
        # label the pixels

        fig.text(0.5,0.01, "column (pixel)", ha='center', fontsize = 13)
        fig.text(0.01, 0.5, "row (pixel)", va='center', rotation='vertical', fontsize = 13)

        # - - - - - - - - - -

        plt.subplots_adjust(top=0.95, right = 0.99, bottom = 0.04, left = 0.04)

        plt.suptitle(r"T0 = {} $\pm$ 2 d".format(peak ),y=0.98, fontsize = 12)
        plt.xlim(peak-2,peak+2)

        return fig
        
        
def rebin(arr,new_shape):

    ''''
    function used to rebin the data
    '''
    shape = (new_shape[0], arr.shape[0] // new_shape[0],
        new_shape[1], arr.shape[1] // new_shape[1])
    return arr.reshape(shape).mean(-1).mean(1)

def plot_in_out_TPF(tpf,  T0):

    tpf_list = [tpf.flux.value]
    t_list = [tpf.time.value]
    T0_list = [T0]

    fig = plt.figure(figsize=(9, 2.5 * len(T0_list)))
    
    plt.figure(figsize=(9,2.5*len(T0_list)))

    plt.tight_layout()

    count = 0 # keep track of how many images have been plotted to that they appear on a subgrid of plots which has three columns

    # loop through all of the list of PCA corrected flux vs time arrays for each marked transit-event
    for idx, tpf_filt in enumerate(tpf_list): # idx is for each maked transit-event

        T0 = T0_list[idx] # the time of the transit-like event
        t = t_list[idx] # the time array

        intr = abs(T0-t) < 0.25  # create a mask of the in transit times
        oot = (abs(T0-t) < 0.5) * (abs(T0-t) < 0.3)  # create a mask of the out of transit times
        img_intr = tpf_filt[intr,:,:].sum(axis=0)/float(intr.sum()) # apply the masks and normalize the flux
        img_oot = tpf_filt[oot,:,:].sum(axis=0)/float(oot.sum())
        img_diff = img_oot-img_intr # calculate the diffefence image (out of transit minus in-transit)

        
        # ---- PLOT -------

        # in transit
        count += 1 # add to the count before each plot
        ax = fig.add_subplot(len(T0_list), 3, count)
        ax.axis('off')
        im = ax.imshow(img_intr, cmap=plt.cm.viridis, origin = 'lower')
        fig.colorbar(im, ax = ax, fraction=0.046, pad=0.04)
        ax.set_title("t = {} days \n In Transit Flux (e-/candence)".format(T0), fontsize = 9 )

        # out of transit
        count += 1
        ax = fig.add_subplot(len(T0_list), 3, count)
        ax.axis('off')
        im = ax.imshow(img_oot, cmap=plt.cm.viridis, origin = 'lower')
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        plt.title("Out of Transit Flux (e-/candence)", fontsize = 9 )

        # out of transit minus in-transit
        count += 1
        ax = fig.add_subplot(len(T0_list), 3, count)
        ax.axis('off')
        im = ax.imshow(img_diff, cmap=plt.cm.viridis, origin = 'lower')
        fig.colorbar(im, ax = ax, fraction = 0.046, pad = 0.04)
        plt.title("Difference Flux (e-/candence)", fontsize = 9 )


    plt.subplots_adjust(wspace = 0)
    plt.tight_layout()
    return fig

def plot_centroids(lc, transit_time=None, window=None):
        
    # bin the data 
    #lc_bin = lc.bin(7/60/24)
    lc_bin = lc
    
    if (window == None) or (transit_time == None):
        transit_mask = lc_bin.time > 0
    else:
        transit_mask = (lc_bin.time > transit_time - window) & (lc_bin.time < transit_time + window)
        
    # make a plot with three panels so that we can see the lightcurve and the centroid positions 
    fig, ax = plt.subplots(3,1, figsize = (8,5), sharex= True)
    
    # plot the lightcurve in the top panel (in orange) 
    ax[0].plot(lc_bin.time[transit_mask], lc_bin.sap_flux[transit_mask], color = 'darkorange', lw = 0, marker = '.', ms = 3)
    
    # plot the centroid motions in the column direction in the middle panel
    ax[1].plot(lc_bin.time[transit_mask], lc_bin.mom_centr1[transit_mask]-np.nanmean(lc_bin.mom_centr1[transit_mask]), color = 'black', lw = 0, marker = '.', ms = 2, alpha = 0.5)
    ax[1].plot(lc_bin.time[transit_mask], lc_bin.pos_corr1[transit_mask]-np.nanmean(lc_bin.pos_corr1[transit_mask]), color = 'red', lw = 0, marker = '.', ms = 2, alpha = 0.5)
    
    # plot the centroid motions in the row direction in the middle panel
    ax[2].plot(lc_bin.time[transit_mask], lc_bin.mom_centr2[transit_mask] - np.nanmedian(lc_bin.mom_centr2[transit_mask]), color = 'black', lw = 0, marker = '.', ms = 2, alpha = 0.5, label = 'Brightness motion')
    ax[2].plot(lc_bin.time[transit_mask], lc_bin.pos_corr2[transit_mask]- np.nanmedian(lc_bin.pos_corr2[transit_mask]), color = 'red', lw = 0, marker = '.', ms = 2, alpha = 0.5, label = 'Satellite motion')
    
    if (transit_time != None):
        # draw a vertical line at the time of the transit event 
        ax[0].axvline(transit_time, color = 'grey', zorder = -1)
        ax[1].axvline(transit_time, color = 'grey', zorder = -1)
        ax[2].axvline(transit_time, color = 'grey', zorder = -1)
    
    # label the axes
    ax[0].set_ylabel("Flux")
    ax[1].set_ylabel("Column position")
    ax[2].set_ylabel("Row position")
    plt.xlabel("Time (TJD)")
    
    if (window != None) and (transit_time != None):   
        plt.xlim(transit_time - window, transit_time + window)
        
    plt.tight_layout()
    return fig


def odd_even_phase(lc, period, t0, plot_size = False, same_axes = False, binning = False):
    
    
    if binning != False:
        lc = lc.bin(binning/60/24) # you can change the binning factor here if you like
    time = lc.time
    flux = lc.flux
    
    t0_odd = t0
    t0_even = t0 + period
    period = period*2
    
    phase_odd = np.array([-0.5+( ( t - t0_odd-0.5*period) % period) / period for t in time])
    phase_even = np.array([-0.5+( ( t - t0_even-0.5*period) % period) / period for t in time])

    if same_axes == False:
        fig, ax = plt.subplots(1,2, figsize = (10,4), sharey = True)
        
        ax[0].plot(phase_odd, flux, lw = 0, color = 'navy', marker = '.', alpha =0.4)
        ax[1].plot(phase_even, flux, lw = 0, color = 'maroon', marker = '.', alpha =0.4)
        
        ax[0].set_xlabel("Phase")
        ax[0].set_ylabel("Normalized flux")
        ax[1].set_xlabel("Phase")
        
        ax[0].annotate("ODD", (0.3, np.nanmin(flux)), fontsize = 14)
        ax[1].annotate("EVEN", (0.3, np.nanmin(flux)), fontsize = 14)
    
        plt.subplots_adjust(wspace=0.02)
        
        if plot_size != False:
            ax[0].set_xlim(-plot_size, plot_size)
            ax[1].set_xlim(-plot_size, plot_size)
    else:
        fig, ax = plt.subplots(figsize = (4,4))
        
        ax.plot(phase_odd, flux, lw = 0, color = 'navy', marker = '.', alpha =0.4, label = 'odd')
        ax.plot(phase_even, flux, lw = 0, color = 'maroon', marker = '.', alpha =0.4, label = 'even')
        
        ax.set_xlabel("Phase")
        ax.set_ylabel("Normalized flux")
        
        plt.legend()
            
        if plot_size != False:
            ax.set_xlim(-plot_size, plot_size)
    
    return fig

def plot_fp_curves(lc, tpf, epoch_time, period, window, candidate_dir):

    #print(lc, type(lc))
    
    os.makedirs(candidate_dir + "/fp_plots", exist_ok = True)
    transit_mask = (lc.time > epoch_time - 2) & (lc.time < epoch_time + 2)

    fig, ax = plt.subplots(figsize = (8,3))

    plt.plot(lc.time[transit_mask], lc.sap_bkg[transit_mask], color = 'blue', lw = 0, marker = '.', ms = 1)

    plt.axvline(epoch_time) # plot a vertical line at the time of the transi event!

    plt.ylabel("Background flux")
    plt.xlabel("Time (TJD)")
    plt.tight_layout()
    plt.savefig(candidate_dir + "/fp_plots/background_flux.png")

    pixel_level_lc = plot_pixel_level_LC(tpf, epoch_time)
    pixel_level_lc.savefig(candidate_dir + "/fp_plots/pixel_level_lc.png")
    plt.close("all")

    in_out_transit_plot = plot_in_out_TPF(tpf, epoch_time)
    in_out_transit_plot.savefig(candidate_dir + "/fp_plots/in_out_transit_plot.png")
    plt.close("all")

    centroids_plot = plot_centroids(lc, epoch_time, window)
    centroids_plot.savefig(candidate_dir + "/fp_plots/centroids_plot.png")
    plt.close("all")

    odd_even_transit_plot = odd_even_phase(lc, period, epoch_time)
    odd_even_transit_plot.savefig(candidate_dir + "/fp_plots/odd_even_transit_plot.png")
    plt.close("all")

    return 1

logging.basicConfig(level=logging.INFO)

#a= get_planet_data("TIC 19028197")
#p = process_planet_data("TIC 19028197", candidates = 3)
        