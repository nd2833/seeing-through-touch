"""Run one cell of a study (one label level x one touch-noise level, 10 seeds) and save results.

Example:
    python run_study.py --labels 1 --sigma 0.3 --seed0 200 --out results/study2_sigma0.3_L1.json
"""
import argparse, json, os
from sim import run_seed

p = argparse.ArgumentParser()
p.add_argument("--labels", type=int, required=True, help="labeled examples per class (1 or 3)")
p.add_argument("--sigma", type=float, required=True, help="touch noise SD (0.3 or 0.6)")
p.add_argument("--seed0", type=int, required=True, help="first seed; 10 consecutive seeds are run")
p.add_argument("--out", required=True, help="output JSON path")
a = p.parse_args()

out = [run_seed(s, a.labels, a.sigma) for s in range(a.seed0, a.seed0 + 10)]
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
json.dump({"labels_per_class": a.labels, "sigma_t": a.sigma, "seeds": list(range(a.seed0, a.seed0 + 10)),
           "runs": [{"final": r, "curves": c} for r, c in out]}, open(a.out, "w"), indent=1)
print("saved", a.out)
