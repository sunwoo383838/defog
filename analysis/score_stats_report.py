import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
run = sys.argv[1]
ref = None
if "--ref" in sys.argv:
    i = sys.argv.index("--ref")
    ref = (json.load(open(sys.argv[i + 1])), sys.argv[i + 2])

rows = [json.loads(l) for l in open(os.path.join(ROOT, "runs", run, "train", "score_stats.jsonl"))]
rows.sort(key=lambda r: r["step"])
steps = [r["step"] for r in rows]
n_layers = len(rows[0]["layers"])
COLORS = ["#257de0", "#f47230", "#2a9d5c", "#9b51e0", "#c0392b", "#7f8c8d"]
INK, MUTED = "#1f1f1f", "#6b6b6b"
panels = [("abs_median", "median |score|", True), ("abs_p99", "99th percentile |score|", True),
          ("abs_max", "max |score|", True), ("attn_entropy_mean", "mean attention entropy (nats)", False)]

plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED})
fig, axes = plt.subplots(1, 4, figsize=(16, 4))
for ax, (key, title, logy) in zip(axes, panels):
    for li in range(n_layers):
        ax.plot(steps, [r["layers"][li][key] for r in rows], color=COLORS[li], lw=2, marker="o", ms=4,
                label=f"layer {li}")
        if ref:
            rs = sorted(int(k) for k in ref[0])
            ax.plot(rs, [ref[0][str(s)]["bf16"]["layers"][li][key] for s in rs], color=COLORS[li], ls="none",
                    marker="x", ms=7, mew=1.5)
    if key == "abs_max":
        ax.axhline(65504, color=INK, ls="--", lw=1, label="fp16 max (65504)")
    if key == "attn_entropy_mean":
        ax.axhline(rows[0]["layers"][0]["log_n_valid_mean"], color=INK, ls="--", lw=1, label="uniform attention")
    if logy:
        ax.set_yscale("log")
    ax.set_title(title, color=INK)
    ax.set_xlabel("training step")
    ax.grid(axis="y", alpha=0.25)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
axes[0].legend(fontsize=7, frameon=False)
axes[2].legend(fontsize=7, frameon=False, handles=axes[2].get_lines()[-1:])
axes[3].legend(fontsize=7, frameon=False, handles=axes[3].get_lines()[-1:])
sub = f"x = {ref[1]}" if ref else ""
fig.suptitle(f"{run}: pre-softmax attention score per layer (all training graphs, fixed noise, "
             f"{rows[0]['precision']}). {sub}", fontsize=10, color=INK)
fig.tight_layout()
out = os.path.join(ROOT, "figures", f"{run}_score_stats.png")
fig.savefig(out, dpi=200)
print("saved", out)
for r in rows:
    print(r["step"], " | ".join(f"L{l['layer']} med {l['abs_median']:.3g} p99 {l['abs_p99']:.3g} "
                                f"max {l['abs_max']:.3g} H {l['attn_entropy_mean']:.3f}" for l in r["layers"]))
