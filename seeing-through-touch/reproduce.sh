#!/usr/bin/env bash
# Regenerate every result in the manuscript (about 20 minutes on a laptop CPU), then print Table 1 and the tests.
set -euo pipefail
cd "$(dirname "$0")"

# Study 1: touch noise 0.3, seeds 100-109
python run_study.py --labels 1 --sigma 0.3 --seed0 100 --out results/study1_sigma0.3_L1.json
python run_study.py --labels 3 --sigma 0.3 --seed0 100 --out results/study1_sigma0.3_L3.json

# Study 2 (preregistered replication): new seeds 200-209, two noise levels
python run_study.py --labels 1 --sigma 0.3 --seed0 200 --out results/study2_sigma0.3_L1.json
python run_study.py --labels 3 --sigma 0.3 --seed0 200 --out results/study2_sigma0.3_L3.json
python run_study.py --labels 1 --sigma 0.6 --seed0 200 --out results/study2_sigma0.6_L1.json
python run_study.py --labels 3 --sigma 0.6 --seed0 200 --out results/study2_sigma0.6_L3.json

python analyze.py
python make_figure.py
