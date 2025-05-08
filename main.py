#!/usr/bin/env python
import sys
import warnings

from datetime import datetime

import logging
import uuid

from dotenv import load_dotenv

from utils.utils import *
from utils.get_data import *

from exoplanet import ExoplanetSearch, FalsePositiveChecker

warnings.filterwarnings("ignore", category=SyntaxWarning, module="pysbd")



d = load_dotenv()

def setup():
    planet_id = "TIC 19028197"
    sector = 71
    author = "TESS-SPOC"
    candidates = 3
    tests_to_run = {
        "bg_flux" : True,
        "pixel_level_lc" : True,
        "odd_even_transit" : True,
        "centroid_motion" : False,
        "in_out_transit" : True
    }

    return planet_id, author, sector, candidates, tests_to_run
    

def run():

    planet_id, author, sector, candidates, tests_to_run = setup()
    try:
        exoplanet_search = ExoplanetSearch(planet_id, author, sector, candidates)
        exoplanet_search.download_data()
        exoplanet_search.process_data()
        results = exoplanet_search.classify_and_summarize()
        #print(results)
        fp_checker = FalsePositiveChecker(results)
        data = fp_checker.plot_fp_data()
        results = fp_checker.perform_tests(data, tests_to_run)
        #print(results)
        with open(exoplanet_search.data_dir + "/results.json", "w") as f:
            json.dump(results, f, indent = 4)
        
        filtered_data = [d for d in results if not d["is_fp"]]
        #filtered_data = results

        df = pd.read_json(json.dumps(filtered_data))
        df = df.sort_values("period")
        df["duplicate"] = 0
        for i in range(len(df) - 1):
            if df.iloc[i + 1]["period"] - df.iloc[i]["period"] <= 0.01:
                if df.iloc[i]["score"] >= df.iloc[i+1]["score"]:
                    df.at[i+1, "duplicate"] = 1
                else:
                    df.at[i, "duplicate"] = 1
        
        df.to_csv(exoplanet_search.data_dir + "/final_data.csv")
    except Exception as e:
        raise Exception(f"An error occurred while running: {e}")

run()
