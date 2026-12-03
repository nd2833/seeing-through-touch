"""Reproduce Table 1 and the statistical tests reported in the manuscript from results/*.json.

Tests are one-sided paired t-tests across the 10 seeds of each cell, Holm-corrected
within each hypothesis across the cells of a study.
"""
import json
import numpy as np
from scipy.stats import t as tdist

CELLS = [("Study 1, 1 label", "results/study1_sigma0.3_L1.json"),
         ("Study 1, 3 labels", "results/study1_sigma0.3_L3.json"),
         ("Study 2, sigma=0.3, 1 label", "results/study2_sigma0.3_L1.json"),
         ("Study 2, sigma=0.3, 3 labels", "results/study2_sigma0.3_L3.json"),
         ("Study 2, sigma=0.6, 1 label", "results/study2_sigma0.6_L1.json"),
         ("Study 2, sigma=0.6, 3 labels", "results/study2_sigma0.6_L3.json")]
ROWS = [("Imagined vision, at loss", None),
        ("Plasticity, after retraining", "Plasticity (teacher + imagined vision)"),
        ("Teacher, touch fine-tune", "Teacher, touch fine-tune"),
        ("No teacher, touch fine-tune", "No teacher, touch fine-tune"),
        ("R-SSL (never had vision)", "R-SSL (touch only + denoising)"),
        ("R (never had vision, supervised)", "R (touch only, supervised)")]


def load(path):
    runs = json.load(open(path))["runs"]
    vals = {"Imagined vision, at loss": np.array([r["curves"]["Plasticity"]["0"] for r in runs]) * 100}
    for label, key in ROWS[1:]:
        vals[label] = np.array([r["final"][key]["all"] for r in runs]) * 100
    vals["_step100_plast"] = np.array([r["curves"]["Plasticity"]["100"] for r in runs]) * 100
    vals["_step100_noteach"] = np.array([r["curves"]["No teacher FT"]["100"] for r in runs]) * 100
    return vals


def paired(a, b):
    d = a - b
    t = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
    return d.mean(), t, tdist.sf(t, len(d) - 1)


def holm(ps):
    order = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * ps[i]); adj[i] = min(1.0, run)
    return adj


data = {name: load(path) for name, path in CELLS}

print("Table 1. Touch-only test accuracy (%), mean +/- SD across 10 seeds\n")
print("Condition".ljust(36) + "".join(n.ljust(30) for n, _ in CELLS))
for label, _ in ROWS:
    print(label.ljust(36) + "".join(f"{data[n][label].mean():.1f} +/- {data[n][label].std(ddof=1):.1f}".ljust(30)
                                    for n, _ in CELLS))


def report(title, cells, a_key, b_key):
    stats = [paired(data[c][a_key], data[c][b_key]) for c in cells]
    adj = holm(np.array([s[2] for s in stats]))
    print(f"\n{title}")
    for c, (m, t, p), pa in zip(cells, stats, adj):
        print(f"  {c:30s} diff {m:+.1f} pts  t(9) = {t:.2f}  p = {p:.2g}  Holm p = {pa:.2g}")


s1 = [n for n, _ in CELLS[:2]]; s2 = [n for n, _ in CELLS[2:]]
report("Study 1: plasticity after retraining vs R-SSL", s1, "Plasticity, after retraining", "R-SSL (never had vision)")
report("Study 1: plasticity vs no-teacher fine-tune, 100 steps after loss", s1, "_step100_plast", "_step100_noteach")
report("Study 2 (H3a): imagined vision at loss vs R-SSL final", s2, "Imagined vision, at loss", "R-SSL (never had vision)")
report("Study 2 (H3b): imagined vision at loss vs same model after retraining", s2, "Imagined vision, at loss",
       "Plasticity, after retraining")
