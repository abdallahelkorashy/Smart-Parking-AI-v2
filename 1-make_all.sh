#!/bin/bash
# Reproduces every number, plot and video in results/ (about 3-4 minutes).
set -e
python3 -m src.scenario_gen
python3 -m tests.test_search
python3 -m src.run sbs --scenario scenarios/garage_02_busy.txt --tag sidebyside
python3 -m src.run sbs --scenario scenarios/garage_03_multifloor.txt --tag multifloor_sbs
python3 -m src.run still --scenario scenarios/garage_03_multifloor.txt --tag multifloor_route
python3 -m src.run algos --scenario scenarios/garage_02_busy.txt --tag busy
python3 -m src.run algos --scenario scenarios/garage_03_multifloor.txt --tag multifloor
python3 -m src.run algos --scenario scenarios/garage_05_ga_batches.txt --tag showcase
python3 -m src.run predict
python3 -m src.run robust
python3 -m src.run sbs --scenario scenarios/garage_04_prediction.txt --tag prediction_sbs --ai pred
python3 -m src.run ga
python3 -m src.run dashboard
python3 -m src.run sbs --scenario scenarios/garage_05_ga_batches.txt --tag showcase --ai full --fps 8
