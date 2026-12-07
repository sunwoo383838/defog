import ast
import glob
import json
import os
import pickle
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
run = sys.argv[1]
ds = run.split("_")[0]
RUN = os.path.join(ROOT, "runs", run)
BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#1f1f1f", "#6b6b6b"

rows = []
dirs = [d for d in glob.glob(os.path.join(RUN, "eval_step*")) if re.fullmatch(r"eval_step\d+", os.path.basename(d))]
for d in sorted(dirs, key=lambda p: int(p.split("step")[-1])):
    step = int(d.split("step")[-1])
    res_files = glob.glob(os.path.join(d, "test_epoch*_res_*.txt"))
    if not res_files:
        print("no result in", d)
        continue
    res = {}
    for line in open(res_files[0]):
        k, v = line.split(": ", 1)
        res[k] = ast.literal_eval(v.strip())
    t_start = t_metrics = t_end = None
    for line in open(os.path.join(d, "eval.log"), errors="ignore"):
        m = re.match(r"(\d+) (.*)", line)
        if not m:
            continue
        ts, msg = int(m.group(1)), m.group(2)
        if t_start is None and "Starting to sample" in msg:
            t_start = ts
        if t_metrics is None and "Computing sampling metrics" in msg:
            t_metrics = ts
        if "Finished testing" in msg:
            t_end = ts
    wall = json.load(open(os.path.join(d, "time.json")))["wall_s"]
    rows.append(dict(step=step, metrics=res, wall_s=wall,
                     sampling_s=(t_metrics - t_start) if t_start and t_metrics else None,
                     metrics_s=(t_end - t_metrics) if t_metrics and t_end else None))

ref = pickle.load(open(os.path.join(ROOT, "data", ds, "ref_metrics.pkl"), "rb"))["test"]
ref_val = None
rv = os.path.join(ROOT, "runs", "ref_validity", "ref_validity.json")
if ds == "sbm" and os.path.exists(rv):
    ref_val = json.load(open(rv))["test"]

json.dump(dict(run=run, rows=rows, ref_mmd_train_vs_test=ref, ref_test_validity=ref_val),
          open(os.path.join(RUN, "eval_summary.json"), "w"), indent=1)

steps = [r["step"] for r in rows]
acc_key = "sbm_acc" if ds == "sbm" else "planar_acc"
mmds = ["degree", "clustering", "orbit", "spectre", "wavelet"]

plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED})
fig, axes = plt.subplots(2, 3, figsize=(13, 7))
ax = axes[0, 0]
for key, color, lab in [(acc_key, BLUE, acc_key),
                        ("sampling/frac_unic_non_iso_valid", ORANGE, "V.U.N.")]:
    m = [r["metrics"][key][0] for r in rows]
    s = [r["metrics"][key][1] for r in rows]
    ax.errorbar(steps, m, yerr=s, color=color, lw=2, marker="o", ms=6, capsize=3, label=lab)
    ax.annotate(f"{m[-1]:.3f}", (steps[-1], m[-1]), xytext=(6, 0), textcoords="offset points",
                va="center", color=INK, fontsize=8)
if ds == "sbm":
    if ref_val:
        ax.axhline(ref_val["mean"], color=INK, ls="--", lw=1.2)
        ax.axhspan(ref_val["mean"] - ref_val["std"], ref_val["mean"] + ref_val["std"], color=MUTED,
                   alpha=0.15, lw=0,
                   label=f"Real test graphs: {acc_key} {ref_val['mean']:.3f}±{ref_val['std']:.3f} ({len(ref_val['repeats'])} fits)")
ax.set_ylim(0, 1.02)
ax.set_title(f"{acc_key} and V.U.N. (mean ± std over 5 folds of 40)", color=INK)
ax.legend(fontsize=7, frameon=False, loc="lower right")

for ax, key in zip(axes.flat[1:], mmds):
    m = np.array([r["metrics"][key][0] for r in rows])
    s = np.array([r["metrics"][key][1] for r in rows])
    ax.errorbar(steps, m, yerr=s, color=BLUE, lw=2, marker="o", ms=6, capsize=3)
    ax.axhline(ref[key], color=INK, ls="--", lw=1.2, label=f"train vs test: {ref[key]:.4f}")
    ax.set_yscale("log")
    ax.set_title(f"{key} MMD (lower is better)", color=INK)
    ax.legend(fontsize=7, frameon=False)
for ax in axes.flat:
    ax.set_xticks(steps)
    ax.set_xticklabels([f"{s // 1000}k" for s in steps])
    ax.set_xlabel("training step")
    ax.grid(axis="y", alpha=0.25)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
times = ", ".join(f"{r['step'] // 1000}k: {r['wall_s'] / 60:.1f} min" for r in rows)
fig.suptitle(f"{run}: test-set evaluation by checkpoint (200 samples, 1000 sampling steps). "
             f"Eval wall time {times}", fontsize=10, color=INK)
fig.tight_layout()
out = os.path.join(ROOT, "figures", f"{run}_eval.png")
fig.savefig(out, dpi=200)
print("saved", out)
for r in rows:
    print(r["step"], {k: round(r["metrics"][k][0], 4) for k in [acc_key, "sampling/frac_unic_non_iso_valid"] + mmds},
          "wall", r["wall_s"], "sampling", r["sampling_s"], "metrics", r["metrics_s"])
