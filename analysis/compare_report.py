import ast, glob, json, os, re, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
ds, seed, T, conds = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4:]
final = {"sbm": 25000, "planar": 50000}[ds]
NAMES = {"A": "A baseline", "B": "B oracle", "C": "C on-the-fly", "D": "D feature"}
COL = {"A": "#257de0", "B": "#f47230", "C": "#00b894", "D": "#f2a600"}
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#d9d9d9"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED})


def style(ax):
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def read_res(d):
    f = glob.glob(os.path.join(d, "test_epoch*_res_*general.txt"))
    if not f:
        return None
    return {k: ast.literal_eval(v.strip()) for k, v in (l.split(": ", 1) for l in open(f[0]))}


runs, missing = {}, []
for c in conds:
    run = f"{ds}_{c}_s{seed}"
    ed = os.path.join(ROOT, "runs", run, f"eval_step{final}_T{T}_f10")
    res = read_res(ed)
    if res is None:
        missing.append(run)
        continue
    wall = json.load(open(os.path.join(ed, "time.json")))["wall_s"]
    jr = os.path.join(ed, "validity_repeat.json")
    runs[c] = dict(run=run, res=res, wall_s=wall, judge=json.load(open(jr)) if os.path.exists(jr) else None)
print("missing:", missing)

acc = "sbm_acc" if ds == "sbm" else "planar_acc"
ref_val = None
if ds == "sbm":
    ref_val = json.load(open(os.path.join(ROOT, "runs", "ref_validity", "ref_validity.json")))["test"]

present = [c for c in conds if c in runs]
w = 0.8 / max(1, len(present))
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw=dict(width_ratios=[1, 2.4]))
g1 = [(acc, acc), ("sampling/frac_unic_non_iso_valid", "V.U.N.")]
for i, c in enumerate(present):
    x = np.arange(len(g1)) + (i - (len(present) - 1) / 2) * w
    m = [runs[c]["res"][k][0] for k, _ in g1]
    s = [runs[c]["res"][k][1] for k, _ in g1]
    ax1.bar(x, m, w * 0.92, yerr=s, color=COL[c], capsize=3, error_kw=dict(ecolor=INK, lw=1),
            label=NAMES[c])
    for xx, mm in zip(x, m):
        ax1.text(xx, 0.015, f"{mm:.2f}", ha="center", va="bottom", fontsize=7, color="white")
    j = runs[c]["judge"]
    if j:
        ax1.plot([x[0] + w * 0.25] * 2, [j["validity_min"], j["validity_max"]], color=INK, lw=5, alpha=0.45,
                 solid_capstyle="butt")
if ref_val:
    ax1.axhline(ref_val["mean"], color=INK, ls="--", lw=1.1)
    ax1.axhspan(ref_val["mean"] - ref_val["std"], ref_val["mean"] + ref_val["std"], color=MUTED, alpha=0.15, lw=0)
    ax1.text(1.45, 0.82, f"real test graphs\n{ref_val['mean']:.3f} ± {ref_val['std']:.3f}", ha="right",
             va="bottom", fontsize=7, color=INK)
ax1.set_xticks(range(len(g1)))
ax1.set_xticklabels([l for _, l in g1])
ax1.set_ylim(0, 1)
ax1.set_title(f"{acc} and V.U.N. (higher is better)", color=INK)
judge_txt = "; ".join(f"{c}: {runs[c]['judge']['validity_min']:.3f}-{runs[c]['judge']['validity_max']:.3f}"
                      for c in present if runs[c]["judge"])
ax1.text(0, -0.16, "Error bar: std over 10 folds of 40. Grey bar on sbm_acc: judge noise\n"
         f"(5 re-fits of the same samples; {judge_txt})", transform=ax1.transAxes, fontsize=7,
         color=MUTED, va="top")
style(ax1)

g2 = ["degree", "clustering", "orbit", "spectre", "wavelet", "average"]
for i, c in enumerate(present):
    x = np.arange(len(g2)) + (i - (len(present) - 1) / 2) * w
    m = [runs[c]["res"][f"{k}_ratio"][0] for k in g2]
    s = [runs[c]["res"][f"{k}_ratio"][1] for k in g2]
    ax2.bar(x, m, w * 0.92, yerr=s, color=COL[c], capsize=3, error_kw=dict(ecolor=INK, lw=1), label=NAMES[c])
ax2.axhline(1, color=INK, ls="--", lw=1.1)
ax2.text(len(g2) - 0.5, 1.03, "train vs test = 1", ha="right", va="bottom", fontsize=7, color=INK)
ax2.set_xticks(range(len(g2)))
ax2.set_xticklabels(g2)
ax2.set_ylim(bottom=0)
ax2.set_title("MMD ratio to train-vs-test MMD (lower is better)", color=INK)
ax2.legend(frameon=False, fontsize=8, loc="upper left")
style(ax2)
fig.suptitle(f"{ds.upper()} seed {seed}: final checkpoint ({final // 1000}k steps), {T} sampling steps, "
             f"400 samples" + (f"  [missing: {', '.join(missing)}]" if missing else ""), color=INK, fontsize=10)
fig.tight_layout()
out1 = os.path.join(ROOT, "figures", f"{ds}_s{seed}_compare_metrics.png")
fig.savefig(out1, dpi=200)
print("saved", out1)

def bias_traj(run):
    d = os.path.join(ROOT, "runs", run, "train", "checkpoints", run)
    out = {}
    for f in glob.glob(os.path.join(d, "step=*.ckpt")):
        st = int(re.search(r"step=(\d+)", f).group(1))
        sd = torch.load(f, map_location="cpu", weights_only=False)["state_dict"]
        bs = sorted(k for k in sd if k.endswith("b_same"))
        if not bs:
            return None
        out[st] = dict(b_same=[sd[k].float().tolist() for k in bs],
                       b_diff=[sd[k.replace("b_same", "b_diff")].float().tolist() for k in bs])
    return dict(sorted(out.items())) or None


def norm_entropy(run):
    out = {}
    p = os.path.join(ROOT, "runs", run, "train", "score_stats.jsonl")
    if os.path.exists(p):
        for l in open(p):
            r = json.loads(l)
            if "attn_entropy_norm_mean" in r["layers"][0]:
                out[r["step"]] = [x["attn_entropy_norm_mean"] for x in r["layers"]]
    q = os.path.join(ROOT, "runs", run, "score_stats_norm_entropy.json")
    if os.path.exists(q):
        for st, r in json.load(open(q)).items():
            out.setdefault(int(st), [x["attn_entropy_norm_mean"] for x in r["bf16"]["layers"]])
    return dict(sorted(out.items()))


allc = [c for c in conds if os.path.isdir(os.path.join(ROOT, "runs", f"{ds}_{c}_s{seed}", "train"))]
bias = {c: bias_traj(f"{ds}_{c}_s{seed}") for c in allc}
ent = {c: norm_entropy(f"{ds}_{c}_s{seed}") for c in allc}
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
ax = axes[0]
bc = [c for c in allc if bias[c] and final in bias[c]]
nl = len(next(iter(ent.values()))[final]) if ent and any(final in e for e in ent.values()) else 4
L = np.arange(nl)
for i, c in enumerate(bc):
    b = bias[c][final]
    for key, mk, off in (("b_same", "o", -0.12), ("b_diff", "s", 0.12)):
        arr = np.array(b[key])
        xo = L + off + (i - (len(bc) - 1) / 2) * 0.05
        ax.scatter(np.repeat(xo, arr.shape[1]), arr.ravel(), s=14, color=COL[c], marker=mk, alpha=0.45, lw=0)
        ax.plot(xo, arr.mean(1), color=COL[c], marker=mk, ms=8, lw=0 if key == "b_same" else 0,
                mfc=COL[c] if key == "b_same" else "white", mew=1.6,
                label=f"{NAMES[c]}: {key} (head mean)")
ax.axhline(0, color=INK, lw=1, ls="--")
ax.text(nl - 0.6, 0, " A: no bias (= 0)", va="bottom", ha="right", fontsize=7, color=INK)
ax.set_xticks(L)
ax.set_xticklabels([f"layer {l}" for l in L])
ax.set_title(f"Learned bias per layer at {final // 1000}k (small dots: heads)", color=INK)
ax.legend(frameon=False, fontsize=7)
style(ax)

ax = axes[1]
for c in bc:
    steps = list(bias[c])
    for l in range(nl):
        gap = [np.mean(np.array(bias[c][s]["b_same"][l]) - np.array(bias[c][s]["b_diff"][l])) for s in steps]
        ax.plot(steps, gap, color=COL[c], lw=2, marker="o", ms=5, alpha=0.35 + 0.65 * (l + 1) / nl,
                label=f"{NAMES[c]}" if l == nl - 1 else None)
        ax.annotate(f"L{l}", (steps[-1], gap[-1]), xytext=(4, 0), textcoords="offset points", fontsize=7,
                    color=INK, va="center")
ax.axhline(0, color=INK, lw=1, ls="--")
ax.set_xlabel("training step")
ax.set_title("b_same - b_diff (head mean) vs step; darker = deeper layer", color=INK)
ax.legend(frameon=False, fontsize=7)
style(ax)

ax = axes[2]
w3 = 0.8 / max(1, len(allc))
for i, c in enumerate(allc):
    if final not in ent[c]:
        continue
    x = L + (i - (len(allc) - 1) / 2) * w3
    ax.bar(x, ent[c][final], w3 * 0.92, color=COL[c], label=NAMES[c])
    for xx, v in zip(x, ent[c][final]):
        ax.text(xx, v + 0.002, f"{v:.3f}", ha="center", va="bottom", fontsize=6, color=INK, rotation=90)
ax.axhline(1, color=INK, lw=1, ls="--")
ax.set_ylim(0.85, 1.03)
ax.set_xticks(L)
ax.set_xticklabels([f"layer {l}" for l in L])
ax.set_title(f"Attention entropy / ln(#nodes) at {final // 1000}k (1 = uniform)", color=INK)
ax.legend(frameon=False, fontsize=7, loc="lower left")
style(ax)
fig.suptitle(f"{ds.upper()} seed {seed}: community bias and attention entropy (all training graphs, fixed noise)",
             color=INK, fontsize=10)
fig.tight_layout()
out2 = os.path.join(ROOT, "figures", f"{ds}_s{seed}_compare_bias_entropy.png")
fig.savefig(out2, dpi=200)
print("saved", out2)

summary = dict(T=T, final_step=final, missing=missing,
               metrics={c: dict(run=runs[c]["run"], wall_s=runs[c]["wall_s"], res=runs[c]["res"],
                                judge=runs[c]["judge"]) for c in runs},
               bias=bias, norm_entropy=ent)
json.dump(summary, open(os.path.join(ROOT, "runs", f"{ds}_s{seed}_compare.json"), "w"), indent=1)
for c in runs:
    r = runs[c]["res"]
    print(c, "validity %.3f±%.3f VUN %.3f±%.3f avg ratio %.2f±%.2f" % (*r[acc], *r["sampling/frac_unic_non_iso_valid"],
                                                                          *r["average_ratio"]), "wall", runs[c]["wall_s"])
for c in bc:
    b = bias[c][final]
    print(c, "b_same", [round(float(np.mean(x)), 3) for x in b["b_same"]], "b_diff", [round(float(np.mean(x)), 3) for x in b["b_diff"]])
for c in allc:
    print(c, "norm entropy", {k: [round(x, 4) for x in v] for k, v in ent[c].items() if k == final})
