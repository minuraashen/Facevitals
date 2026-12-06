#!/bin/bash
# Round 1 submission artifacts for the held-out split: pre-extract the constraint traces in parallel, then run the repository entry point unchanged on the cache.
cd /home/sanugi/facevitals/Facevitals
export OMP_NUM_THREADS=1
.venv/bin/python tools/extract_traces.py --conditions c1_50 c4_640x480 c5_ondevice --ids-file cache/SpectraPhys_Final/ids_test.txt --workers 14 --cache cache/traces > results/SpectraPhys_Final/sub_extract1.log 2>&1
.venv/bin/python tools/extract_traces.py --conditions c5 --ids-file cache/SpectraPhys_Final/ids_test.txt --workers 14 --cache cache/traces > results/SpectraPhys_Final/sub_extract2.log 2>&1
.venv/bin/python process_round1.py --split test --use-cache --out results/SpectraPhys_Final/Round1_Baseline > results/SpectraPhys_Final/sub_process.log 2>&1
