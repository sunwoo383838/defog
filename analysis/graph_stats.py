import json
import os
import pickle
import sys
import warnings

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import normalized_mutual_info_score as nmi

from community.louvain import louvain_labels


def stats(A, labels=None):
    A = np.asarray(A, bool).copy()
    np.fill_diagonal(A, False)
    n = A.shape[0]
    lab = louvain_labels(A) if labels is None else np.asarray(labels)
    same = lab[:, None] == lab[None, :]
    np.fill_diagonal(same, False)
    off = ~same
    np.fill_diagonal(off, False)
    u, cnt = np.unique(lab, return_counts=True)
    return {"n": n, "mean_deg": float(A.sum() / n), "n_blocks": int((cnt > 1).sum()),
            "block_sizes": cnt[cnt > 1].tolist(), "singletons": int((cnt == 1).sum()),
            "intra": float(A[same].sum() / max(same.sum(), 1)),
            "inter": float(A[off].sum() / max(off.sum(), 1)), "labels": lab}


def load_gen(path):
    return [(np.asarray(E) > 0) for _, E in pickle.load(open(path, "rb"))]


sets = {"train": [a.numpy() > 0 for a in torch.load(f"{ROOT}/data/sbm/raw/train.pt")]}
val = [a.numpy() > 0 for a in torch.load(f"{ROOT}/data/sbm/raw/val.pt")]
for c in "ABC":
    p = f"{ROOT}/runs/sbm_{c}_s0/eval_step25000_T100_f10/generated_samples_rank0.pkl"
    sets[c] = load_gen(p)
dumps = {}
for m in ("oracle", "none", "onthefly"):
    p = f"{ROOT}/runs/sbm_B_s0/diag_sample_{m}_step25000_T100_f10/sample_partitions.pkl"
    if os.path.exists(p):
        dumps[m] = pickle.load(open(p, "rb"))
        sets[f"B|{m}"] = [r["adj"] for r in dumps[m]]

res = {}
S = {}
for name, graphs in sets.items():
    st = [stats(A) for A in graphs]
    S[name] = st
    agg = {k: [float(np.mean([s[k] for s in st])), float(np.std([s[k] for s in st]))]
           for k in ("n", "mean_deg", "n_blocks", "singletons", "intra", "inter")}
    bs = np.concatenate([s["block_sizes"] for s in st])
    agg["block_size"] = [float(bs.mean()), float(bs.std()), float(np.median(bs))]
    agg["n_graphs"] = len(st)
    res[name] = agg
    print(f"{name:12s} n={len(st):3d} nodes {agg['n'][0]:.1f} deg {agg['mean_deg'][0]:.2f}±{agg['mean_deg'][1]:.2f} "
          f"blocks {agg['n_blocks'][0]:.2f}±{agg['n_blocks'][1]:.2f} size {agg['block_size'][0]:.1f}±{agg['block_size'][1]:.1f} "
          f"intra {agg['intra'][0]:.3f} inter {agg['inter'][0]:.4f} singletons {agg['singletons'][0]:.2f}")

train_sizes = sorted({A.shape[0] for A in sets["train"]})
tv = [A.shape[0] for A in sets["train"]] + [A.shape[0] for A in val]
p_exact = float(np.mean([k in train_sizes for k in tv]))
match = {"train_sizes_distinct": len(train_sizes), "n_train": len(sets["train"]),
         "p_exact_under_node_dist": p_exact}
for name in ("A", "B", "C"):
    ks = [A.shape[0] for A in sets[name]]
    match[f"exact_frac_gen_{name}"] = float(np.mean([k in train_sizes for k in ks]))
if "oracle" in dumps:
    d = np.array([abs(r["bank_size"] - r["adj"].shape[0]) for r in dumps["oracle"]])
    kk = np.array([r["adj"].shape[0] for r in dumps["oracle"]]); mm = kk + 0
    mm = np.array([r["bank_size"] for r in dumps["oracle"]])
    match.update({"oracle_dump_exact": float((d == 0).mean()), "oracle_dump_truncated": float((mm > kk).mean()),
                  "oracle_dump_padded": float((mm < kk).mean()), "oracle_dump_absdiff_mean": float(d.mean()),
                  "oracle_dump_absdiff_max": int(d.max())})
    g = []
    for r in dumps["oracle"]:
        sg = stats(r["adj"])
        sp = stats(r["adj"], labels=r["given_labels"])
        gl = np.asarray(r["given_labels"])
        g.append({"nmi": float(nmi(gl, sg["labels"])), "intra_given": sp["intra"], "inter_given": sp["inter"],
                  "n_blocks_given": int((np.unique(gl, return_counts=True)[1] > 1).sum()),
                  "n_blocks_gen": sg["n_blocks"], "exact": r["bank_size"] == r["adj"].shape[0]})
    G = {k: [float(np.mean([x[k] for x in g])), float(np.std([x[k] for x in g]))]
         for k in ("nmi", "intra_given", "inter_given", "n_blocks_given", "n_blocks_gen")}
    for flag in (True, False):
        sub = [x["nmi"] for x in g if x["exact"] == flag]
        G[f"nmi_exact={flag}"] = [float(np.mean(sub)) if sub else None, len(sub)]
    res["B_oracle_given_vs_generated"] = G
    print("B oracle given vs generated:", json.dumps(G))
print("size match:", json.dumps(match))
res["size_match"] = match
os.makedirs(f"{ROOT}/runs/graph_stats", exist_ok=True)
json.dump(res, open(f"{ROOT}/runs/graph_stats/sbm_s0.json", "w"), indent=1)

INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#d9d9d9"
COL = {"train": "#6b6b6b", "A": "#257de0", "B": "#f47230", "C": "#00b894",
       "B|oracle": "#f47230", "B|none": "#c45a1f", "B|onthefly": "#f6a77a"}
LAB = {"train": "train graphs", "A": "A", "B": "B (oracle)", "C": "C",
       "B|oracle": "B ckpt, oracle mask*", "B|none": "B ckpt, no mask", "B|onthefly": "B ckpt, on-the-fly mask"}
plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
names = [n for n in ["train", "A", "B", "C", "B|oracle", "B|none", "B|onthefly"] if n in S]
panels = [("mean_deg", "mean degree"), ("n_blocks", "#blocks (Louvain, >1 node)"),
          ("block_sizes", "block size (nodes)"), ("intra", "intra-block edge density"),
          ("inter", "inter-block edge density")]
fig, axes = plt.subplots(1, 5, figsize=(17, 4.2))
for ax, (key, title) in zip(axes, panels):
    data = [np.concatenate([s[key] for s in S[n]]) if key == "block_sizes" else [s[key] for s in S[n]] for n in names]
    bp = ax.boxplot(data, patch_artist=True, widths=0.6, showfliers=False, medianprops={"color": INK})
    for patch, n in zip(bp["boxes"], names):
        patch.set_facecolor(COL[n]); patch.set_alpha(0.75 if "|" not in n else 0.45); patch.set_edgecolor(MUTED)
    ax.axhline(np.median(data[0]), color=INK, ls=":", lw=0.8)
    ax.set_xticks(range(1, len(names) + 1)); ax.set_xticklabels([LAB[n] for n in names], rotation=40, ha="right")
    ax.set_title(title); ax.grid(axis="y", color=GRID, lw=0.6)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
fig.suptitle("SBM seed 0, final checkpoints, 100 sampling steps, 400 graphs per set; blocks = Louvain partition "
             "(dotted: train median).  *re-run of the B evaluation with partitions saved", fontsize=9)
fig.tight_layout()
fig.savefig(f"{ROOT}/figures/sbm_s0_graph_stats.png", dpi=200)
print("saved figures/sbm_s0_graph_stats.png")

if "oracle" in dumps:
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    ax = axes[0]
    ax.hist([x["nmi"] for x in g if x["exact"]], bins=20, range=(0, 1), alpha=0.7, color="#f47230",
            label=f"exact size in bank (n={sum(x['exact'] for x in g)})")
    ax.hist([x["nmi"] for x in g if not x["exact"]], bins=20, range=(0, 1), alpha=0.7, color="#6b6b6b",
            label=f"closest size (truncated / padded) (n={sum(not x['exact'] for x in g)})")
    ax.set_xlabel("NMI(given oracle partition, Louvain of generated graph)"); ax.set_ylabel("graphs")
    ax.legend(frameon=False, fontsize=7.5); ax.set_title("Does the generated graph follow the given partition?")
    ax = axes[1]
    ax.scatter([x["n_blocks_given"] for x in g], [x["n_blocks_gen"] for x in g], s=8, alpha=0.4, color="#f47230")
    mx = max(max(x["n_blocks_given"] for x in g), max(x["n_blocks_gen"] for x in g)) + 1
    ax.plot([0, mx], [0, mx], color=INK, ls=":", lw=0.8)
    ax.set_xlabel("#blocks in given partition"); ax.set_ylabel("#blocks in generated graph (Louvain)")
    ax.set_title("Block count")
    ax = axes[2]
    tr = S["train"]
    ax.boxplot([[s["intra"] for s in tr], [x["intra_given"] for x in g], [s["intra"] for s in S["B|oracle"]]],
               widths=0.6, showfliers=False)
    ax.set_xticklabels(["train\n(own Louvain)", "B generated\n(given partition)", "B generated\n(own Louvain)"])
    ax.set_title("Intra-block edge density")
    for a in axes:
        a.grid(color=GRID, lw=0.6)
        for sp in ("top", "right"): a.spines[sp].set_visible(False)
    m = match
    fig.suptitle(f"SBM B seed 0, oracle sampling: exact bank size {100*m['oracle_dump_exact']:.0f} %, truncated "
                 f"{100*m['oracle_dump_truncated']:.0f} %, padded {100*m['oracle_dump_padded']:.0f} % "
                 f"(mean |size diff| {m['oracle_dump_absdiff_mean']:.2f}, max {m['oracle_dump_absdiff_max']})",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{ROOT}/figures/sbm_B_s0_oracle_given_vs_generated.png", dpi=200)
    print("saved figures/sbm_B_s0_oracle_given_vs_generated.png")
