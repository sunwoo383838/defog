import json
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
B = os.path.join(ROOT, "runs", "bench")
RUNS = ["sbm_A_bs16", "sbm_A_bs32", "sbm_C_bs16", "planar_A_bs32", "planar_A_bs64", "planar_C_bs32"]
MAX_STEPS = 200
PROPOSED = {"sbm": 25000, "planar": 50000}

res = {}
for r in RUNS:
    log = open(os.path.join(B, r + ".log"), errors="ignore").read()
    ep = [float(x) for x in re.findall(r"Epoch \d+: X_CE.*-- ([0-9.]+)s ", log)]
    spe = MAX_STEPS // len(ep)
    s_step = float(np.mean(ep[1:])) / spe
    mem = max(int(x) for x in open(os.path.join(B, r + ".mem")).read().split())
    ds = r.split("_")[0]
    res[r] = dict(steps_per_epoch=spe, sec_per_step=s_step, it_per_s=1 / s_step, peak_mib=mem,
                  train_hours_at_proposed=s_step * PROPOSED[ds] / 3600, proposed_steps=PROPOSED[ds])
json.dump(res, open(os.path.join(B, "bench_summary.json"), "w"), indent=1)
print(json.dumps(res, indent=1))

fig, axes = plt.subplots(1, 3, figsize=(14, 4))
x = np.arange(len(RUNS))
cols = ["#3366cc" if r.startswith("sbm") else "#dd7733" for r in RUNS]
hatch = ["//" if "_C_" in r else "" for r in RUNS]
names = [r.replace("_", "\n", 1) for r in RUNS]
for ax, key, title, fmt in [
    (axes[0], "it_per_s", "Training speed (it/s, AMP, 200 steps)", "{:.2f}"),
    (axes[1], "peak_mib", "Peak GPU memory (MiB, nvidia-smi)", "{:.0f}"),
    (axes[2], "train_hours_at_proposed", "Projected training time (h)\nSBM 25k steps, Planar 50k steps", "{:.2f}"),
]:
    v = [res[r][key] for r in RUNS]
    bars = ax.bar(x, v, color=cols, alpha=0.75, hatch=hatch, edgecolor="k")
    for b, val in zip(bars, v):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(), fmt.format(val), ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8)
    ax.set_title(title, fontsize=10)
    ax.grid(axis="y", alpha=0.3)
axes[1].axhline(16376, color="r", ls="--", lw=1)
axes[1].text(-0.4, 16376, "A4000 16 GB", color="r", fontsize=8, va="bottom")
axes[2].axhline(4, color="r", ls="--", lw=1)
axes[2].text(-0.4, 4, "4 h limit (train + eval)", color="r", fontsize=8, va="bottom")
fig.suptitle("Reduced DeFoG (4 layers, dx=128, de=32, 4 heads, 1.4M params) - A: baseline, C: on-the-fly Louvain (hatched)", fontsize=10)
fig.tight_layout()
p = os.path.join(ROOT, "figures", "step1_benchmark.png")
fig.savefig(p, dpi=200)
print("saved", p)
