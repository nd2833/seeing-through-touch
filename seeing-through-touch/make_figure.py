"""Draw Fig. 1 of the manuscript from results/*.json (writes Fig1.eps, Fig1.tiff and Fig1.png)."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CELLS = [("σ = 0.3, 1 label", "results/study2_sigma0.3_L1.json"),
         ("σ = 0.3, 3 labels", "results/study2_sigma0.3_L3.json"),
         ("σ = 0.6, 1 label", "results/study2_sigma0.6_L1.json"),
         ("σ = 0.6, 3 labels", "results/study2_sigma0.6_L3.json")]
SERIES = [("Imagined vision, at loss", "#1f5fbf"),
          ("Same model after retraining", "#a6bfe6"),
          ("Teacher, touch fine-tune", "#8c8c8c"),
          ("Never had vision (R-SSL)", "#d2d2d2")]  # solid colors: EPS has no transparency


def values(path):
    runs = json.load(open(path))["runs"]
    get = lambda f: np.array([f(r) for r in runs]) * 100
    return [get(lambda r: r["curves"]["Plasticity"]["0"]),
            get(lambda r: r["final"]["Plasticity (teacher + imagined vision)"]["all"]),
            get(lambda r: r["final"]["Teacher, touch fine-tune"]["all"]),
            get(lambda r: r["final"]["R-SSL (touch only + denoising)"]["all"])]


data = [values(p) for _, p in CELLS]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
fig, ax = plt.subplots(figsize=(7.0, 3.6))
w = 0.2
x = np.arange(len(CELLS))
for j, (name, color) in enumerate(SERIES):
    m = [d[j].mean() for d in data]
    s = [d[j].std(ddof=1) for d in data]
    pos = x + (j - 1.5) * w
    ax.bar(pos, m, w * 0.92, color=color, label=name, yerr=s, capsize=2,
           error_kw={"elinewidth": 0.7, "ecolor": "#333333"})
    for px, mv, sv in zip(pos, m, s):
        ax.text(px, mv + sv + 1.2, f"{mv:.1f}", ha="center", va="bottom", fontsize=7,
                fontweight="bold" if j == 0 else "normal")
ax.set_xticks(x, [c for c, _ in CELLS])
ax.set_ylabel("Touch-only test accuracy (%)")
ax.set_ylim(0, 85)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, ncol=2, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.0))
fig.tight_layout()
for ext, kw in [("eps", {}), ("tiff", {"dpi": 600, "pil_kwargs": {"compression": "tiff_lzw"}}), ("png", {"dpi": 300})]:
    fig.savefig(f"Fig1.{ext}", bbox_inches="tight", **kw)
print("saved Fig1.eps, Fig1.tiff, Fig1.png")
