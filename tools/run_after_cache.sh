#!/bin/bash
# Waits for the preprocessing cache to complete, audits the dataset, then trains the full RepPhys-SSM.
cd /home/sanugi/facevitals/Facevitals
while pgrep -f "datasets/preprocessing.py" >/dev/null; do sleep 20; done
.venv/bin/python tools/audit_repphys.py > results/audit/audit.log 2>&1
.venv/bin/python train.py --name repphys_full > results/audit/train_full.log 2>&1
