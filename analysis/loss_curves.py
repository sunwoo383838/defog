import json
import math
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
out, runs = sys.argv[1], sys.argv[2:]
COL = {"A": "#257de0", "B": "#f47230", "C": "#00b894", "D": "#f2a600", "AnoX": "#8fb8ea", "CnoX": "#80dcc9"}
NAMES = {"A": "A baseline", "B": "B oracle", "C": "C on-the-fly", "AnoX": "A-noX", "CnoX": "C-noX"}
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#d9d9d9"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), gridspec_kw={"width_ratios": [1.4, 1, 1]})
ref_by_t = None
for run in runs:
    ds, cond, seed = re.match(r"(\w+?)_(\w+)_s(\d+)", run).groups()
    col = COL.get(cond, INK)
    lab = f"{NAMES.get(cond, cond)} s{seed}"
    ep, ce = [], []
    for line in open(f"{ROOT}/runs/{run}/train/train.log"):
        m = re.match(r"Epoch (\d+): X_CE: [-\d.]+ -- E_CE: ([-\d.]+)", line)
        if m:
            ep.append(int(m.group(1))); ce.append(float(m.group(2)))
    bs = 16 if ds == "sbm" else 32
    spe = math.ceil(128 / bs)
    steps = (np.array(ep) + 1) * spe
    ce = np.array(ce)
    k = 51
    sm = np.convolve(ce, np.ones(k) / k, mode="valid")
    axes[0].plot(steps, ce, color=col, alpha=0.12, lw=0.5)
    axes[0].plot(steps[k // 2: k // 2 + len(sm)], sm, color=col, lw=1.4, label=f"{lab} train (MA 51 epochs)")
    vp = f"{ROOT}/runs/{run}/val_loss.json"
    if os.path.exists(vp):
        v = json.load(open(vp))
        st = sorted(int(s) for s in v["steps"])
        axes[0].plot(st, [v["steps"][str(s)]["val"] for s in st], "o--", color=col, ms=5, lw=1,
                     label=f"{lab} validation")
        axes[1].plot(st, [v["steps"][str(s)]["val"] for s in st], "o-", color=col, ms=4, label=f"{lab} validation")
        axes[1].plot(st, [v["steps"][str(s)]["train"] for s in st], "s:", color=col, ms=3,
                     label=f"{lab} train, fixed noise")
        last = v["steps"][str(st[-1])]["val_by_t"]
        if ref_by_t is None:
            ref_by_t, ref_lab = np.array(last), lab
        axes[2].plot(v["t_grid"], np.array(last) - ref_by_t, "o-", color=col, ms=4, label=lab)
axes[0].set_title("Edge cross-entropy during training")
axes[0].set_xlabel("optimizer step"); axes[0].set_ylabel("E_CE")
lo = min(l.get_ydata().min() for l in axes[0].lines); axes[0].set_ylim(lo * 0.9, lo * 1.6)
axes[1].set_title("Checkpoint loss (same noise for all runs)"); axes[1].set_xlabel("optimizer step")
axes[2].set_title(f"Validation loss by t at the final step, minus {ref_lab}")
axes[2].set_xlabel("t  (0 = noise, 1 = clean)"); axes[2].axhline(0, color=INK, lw=0.8, ls=":")
for ax in axes:
    ax.grid(color=GRID, lw=0.6); ax.legend(frameon=False, fontsize=7)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
fig.tight_layout()
fig.savefig(f"{ROOT}/figures/{out}.png", dpi=200)
print("saved", f"figures/{out}.png")
