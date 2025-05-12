import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import uuid
import logging
import lightkurve as lk

from astropy.time import Time

from utils.get_data import *

from openai_api import *

class ExoplanetSearch():
    def __init__(self, target_id, author = "TESS-SPOC", sector = None, candidates = 3):
        self.target_id = target_id
        self.author = author
        self.sector = sector
        self.candidates = candidates
        self.r_star = 1
        self.radius_percentile = 2
        self.uuid = uuid.uuid4()
        self.user_dir = f"data/{self.uuid}"
        self.data_dir = f"data/{self.uuid}/{target_id}"
        os.makedirs(self.data_dir, exist_ok = True)
        logging.info(f"Data dir : {self.data_dir}")

    def download_data(self):
        search_result = get_planet_data(self.target_id, author = self.author, sector = self.sector, data_dir = self.data_dir)
        logging.info(f"Total {len(os.listdir(self.data_dir))} results downloaded")
        return search_result
    
    def process_data(self):
        o = process_planet_data(self.target_id, self.candidates, self.r_star, self.radius_percentile, self.data_dir)
    
    def get_planets_data(self):
        all_data = []
        for mission in os.listdir(self.data_dir):
            mission_dir = self.data_dir + "/" + mission
            lc = lk.read(mission_dir + "/lc.fits")
            for candidate in os.listdir(mission_dir + "/raw_data"):
                candidate_dir = mission_dir + "/raw_data/" + candidate
                with open(candidate_dir + "/" + "planet_data.json") as f:
                    planet_data = json.load(f)
                planet_data["candidate"] = candidate
                planet_data["mission"] = mission
                planet_data["data_dir"] = self.data_dir
                planet_data["candidate_dir"] = candidate_dir
                all_data.append(planet_data)
        
        return all_data
    
    def clean_output(self, result):
        result = result.replace("```json", "")
        result = result.replace("```", "")
        return result
    
    def classify_and_summarize(self, save = True):
        all_data = self.get_planets_data()
        results = []
        for d in all_data:
            candidate_dir = d["candidate_dir"]
            lc_image = candidate_dir + "/folded_lc.png"
            classification_prompt = "Analyze the image and tell if it contains a valid folded light curve and does it have a dip around 0 corresponding to a exoplanet\n also provide the explanation and the score for the dip if the dip is clear and significant give a score of 10 else give a score of 0 if there is no dip if the center of dip is off from 0 reduce the score\n always give your answer in a valid json format like the following {\"explanation\" : <your explanation>, \"valid_light_curve\" : <True or False on weather the light curve is a valid folded light curve>, \"dip_score\" : <score of dip from 1 - 10> "
            result = call_openai_api(lc_image, classification_prompt)
            result = self.clean_output(result)
            logging.info(f"Result from OpenAI API : {result}")
            result = json.loads(result)
            d["score"] = result["dip_score"]
            d["valid_light_curve"] = result["valid_light_curve"]
            d["explanation"] = result["explanation"]
            results.append(d)
        if save:
            df = pd.read_json(json.dumps(results))
            df.to_csv(f"{self.data_dir}/classification_result.csv")
        return results

class FalsePositiveChecker():
    def __init__(self, all_data):
        self.all_data = all_data

    def clean_output(self, result):
        result = result.replace("```json", "")
        result = result.replace("```", "")
        return result
    
    def plot_fp_data(self, only_valid = True):
        if not only_valid:
            data = self.all_data
        else:
            data = [d for d in self.all_data if d["score"] >= 7]

        if not data:
            print("Warning: No valid data to plot")
            return []

        mission_tpf = {}
        
        for d in data:
            try:
                lc = pd.read_csv(d["data_dir"] + "/" + d["mission"] + "/lc.csv")
                data_json = f"{d["data_dir"]}/{d["mission"]}/data.json"
                if d["mission"] in mission_tpf.keys():
                    tpf = mission_tpf[d["mission"]]
                    logging.info(f"using cached tpf for {d["mission"]}")
                else:
                    with open(data_json, "r") as f:
                        mission_data = json.load(f)
                        logging.info("Downloading TPF Data")
                        search_result_tpf = lk.search_targetpixelfile(mission_data["id"], author=mission_data["author"])
                        if mission_data["sector"]:
                            search_result_tpf = lk.search_targetpixelfile(mission_data["id"], author=mission_data["author"], sector=mission_data["sector"])
                        else:
                            search_result_tpf = search_result_tpf[np.where(search_result_tpf.table["mission"] == mission_data["mission"])[0]]
                        logging.info(f"Found {len(search_result_tpf)} points")
                        tpf_data = search_result_tpf[np.where(search_result_tpf.table["year"] == mission_data["year"])]
                        logging.info(f"Points after filtering : {len(tpf_data)}")
                        tpf = tpf_data.download()
                        mission_tpf[d["mission"]] = tpf
                o = plot_fp_curves(lc, tpf, d["epoch_time"], d["period"], d["period"] * 0.6, d["candidate_dir"])
            except Exception as e:
                logging.info(f"Error in plotting fp curves for {d["candidate"]}")
                logging.info(e)
                d["score"] = -1
                continue
        
        return data
    
    def check_background_flux(self, image_path):
        prompt = "Check the image and tell weather there is a spike or dip in it at time corresponding to the vertical line there should be a clear dip or a spike missing data is not nexessaryly a dip or a spike\n do not check dips or spikes away from the line\n always return the result in following json loadable format\n {\"explanation\" : <your_explanation>, \"dip_or_spike_at_epoch_time\" : <True or False according to if there is a dip or spike at time corresponding to the vertical line>, \"score\" : <score of dip or spike give 10 if it is clear and significant 0 if there is no dip or spike at time corresponding to vertical line>}"
        result = call_openai_api(image_path, prompt)
        return json.loads(self.clean_output(result))
    
    def check_pixel_level_lc(self, image_path):
        prompt = "Following is a image of a pixel level light curve, each cell is a timeseries data of a lightcurve. Check the image and view individual cells and tell whether there are clear dips or straight lines in any cells apart from the yellow or green colored center cells\n also classify it as asteroid or nearby eclipsing star, if there are clear dips or are T shaped cells other that green or yellow colored center cells it is a nearby eclipsing star\n and if there are straight lines in some group of cells or large spikes, it is an asteroid ignore if there are straight lines in some cells not in a continuous group\n always return the result in following json loadable format\n {\"explanation\" : <your_explanation>, \"asteroid_or_another_star_present\" : <True or False according to if there is an asteroid or a nearby eclipsing star present as described above>, \"classification\" : <asteroid or nearby_star epending on if there is a asteroid or nearby star if there is none return exoplanet>, \"score\" : <score of asteroid or nearby star return 10 if the dip or the t shape for nearby star or the spike of asteroid is significant and clear in the cells other than green and yellow center cells return 0 if there are no asteroids or nearby eclipsing stars>}"
        result = call_openai_api(image_path, prompt)
        return json.loads(self.clean_output(result))
    
    def check_odd_even_transit(self, image_path):
        prompt = "Check the image and tell weather the 2 plots on left and right have have the approximately same size dip at 0 also return an explanation of your answer and the score return 0 if the dips are approximately equal ignore small differences and return 10 if they are clearly different sizes \n always return the result in following json loadable format\n {\"explanation\" : <your_explanation>, \"different_size_dips\" : <True or False according to if the 2 dips in  the plots are different sizes as described asbove>, \"score\" : <score of the dips return 10 is the dips are significantly different and 0 if they are same depth>}"
        result = call_openai_api(image_path, prompt)
        return json.loads(self.clean_output(result))
    
    def check_centroid_motion(self, image_path):
        prompt = "There are 3 plots in the image the top one is flux with a dip at time corresponding to the vertical line exactly  Check the image and tell weather there is a significant dip or spike in the second or the third plot corresponding to the time of vertical line exactly do not consider the dip in first plot \n always return the result in following json loadable format\n {\"explanation\" : <your_explanation>, \"dip_or_spike\" : <True or False according to if there is a dip or spike in any of the second or third plot exactly at time corresponding to the vertical line in the image do not consider the first plot>, \"score\" : <score of the dip or spike return 10 if they are very significant and clear and exacltly on the vertical line return 0 if there are no dips or spikes corresponding to the time with vertical line in second or third plot>}"
        result = call_openai_api(image_path, prompt)
        return json.loads(self.clean_output(result))
    
    def check_in_out_transit(self, image_path):
        prompt = "There are 3 plots in the image left is in transit, center is out transit and right is difference, check the plots and verify if the most bright cell in all the images is at the exact same position and all other cells are lower value. Do not compare the absolute flux values also return a explanation of your answer \n and if you see a continuous band of low brightness or high brightness cells it is an asteroid and mark the answer as different positions as true  \n always return the result in following json loadable format\n {\"explanation\" : <your_explanation>, \"cells_in_different_position\" : <True or False according to if the brightest cell of each plot is in same or different position in each plot as described above mark true if you find an asteroid as told above>, \"score\" : <score of the change in position of the brightest point return 10 if the points are significantly away in the plots return 0 if they are in the same position return 10 if you find an asteroid>}"
        result = call_openai_api(image_path, prompt)
        return json.loads(self.clean_output(result))
    
    def perform_tests(self, data, tests_to_run, save = True):
        all_data = []
        for d in data:
            fp_plots_dir = d["candidate_dir"] + "/fp_plots/"
            d["is_fp"] = False

            if tests_to_run["bg_flux"]:
                background_flux = self.check_background_flux(fp_plots_dir + "background_flux.png")
                d["bg_flux_test_passed"] = not background_flux["dip_or_spike_at_epoch_time"]
                d["bg_flux_score"] = 10 - background_flux["score"]
                d["bg_flux_explanation"] = background_flux["explanation"]
                if d["bg_flux_test_passed"] == False:
                    d["is_fp"] = True

            if tests_to_run["pixel_level_lc"]:
                pixel_level_lc = self.check_pixel_level_lc(fp_plots_dir + "pixel_level_lc.png")
                d["pixel_level_lc_test_passed"] = not pixel_level_lc["asteroid_or_another_star_present"]
                d["pixel_level_lc_classification"] = pixel_level_lc["classification"]
                d["pixel_level_lc_score"] = 10 - pixel_level_lc["score"]
                d["pixel_level_lc_explanation"] = pixel_level_lc["explanation"]
                if d["pixel_level_lc_test_passed"] == False:
                    d["is_fp"] = True

            if tests_to_run["odd_even_transit"]:
                odd_even_transit = self.check_odd_even_transit(fp_plots_dir + "odd_even_transit_plot.png")
                d["odd_even_transit_test_passed"] = not odd_even_transit["different_size_dips"]
                d["odd_even_transit_score"] = 10 - odd_even_transit["score"]
                d["odd_even_transit_explanation"] = odd_even_transit["explanation"]
                if d["odd_even_transit_test_passed"] == False:
                    d["is_fp"] = True

            if tests_to_run["centroid_motion"]:
                centroid_motion = self.check_centroid_motion(fp_plots_dir + "centroids_plot.png")
                d["centroid_motion_test_passed"] = not centroid_motion["dip_or_spike"]
                d["centroid_motion_score"] = 10 - centroid_motion["score"]
                d["centroid_motion_explanation"] = centroid_motion["explanation"]
                if d["centroid_motion_test_passed"] == False:
                    d["is_fp"] = True

            if tests_to_run["in_out_transit"]:
                in_out_transit = self.check_in_out_transit(fp_plots_dir + "in_out_transit_plot.png")
                d["in_out_transit_test_passed"] = not in_out_transit["cells_in_different_position"]
                d["in_out_transit_score"] = 10 - in_out_transit["score"]
                d["in_out_transit_explanation"] = in_out_transit["explanation"]
                if d["in_out_transit_test_passed"] == False:
                    d["is_fp"] = True

            #d["is_fp"] = not (d["bg_flux_test_passed"] and d["pixel_level_lc_test_passed"] and d["odd_even_transit_test_passed"] and d["centroid_motion_test_passed"] and d["in_out_transit_test_passed"])
            all_data.append(d)
        return all_data
