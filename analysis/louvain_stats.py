import itertools
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import torch
from sklearn.metrics import normalized_mutual_info_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from community.louvain import LOUVAIN_RESOLUTION, LOUVAIN_SEED, louvain_labels

N_SEEDS = 10
DATASETS = ["sbm", "planar"]


def stats_for(name):
    adjs = torch.load(os.path.join(ROOT, "data", name, "raw", "train.pt"))
    rows = []
    for adj in adjs:
        A = adj.numpy() > 0
        G = nx.from_numpy_array(A.astype(np.int8))
        labs = [louvain_labels(A, seed=s, resolution=LOUVAIN_RESOLUTION) for s in range(N_SEEDS)]
        base = labs[LOUVAIN_SEED]
        comms = [np.where(base == c)[0].tolist() for c in np.unique(base)]
        Q = nx.community.modularity(G, comms, resolution=LOUVAIN_RESOLUTION)
        nmis = [
            normalized_mutual_info_score(labs[i], labs[j])
            for i, j in itertools.combinations(range(N_SEEDS), 2)
        ]
        rows.append(
            dict(
                n=int(A.shape[0]),
                n_edges=int(A.sum() // 2),
                modularity=float(Q),
                n_comm=int(len(comms)),
                nmi_mean=float(np.mean(nmis)),
                nmi_min=float(np.min(nmis)),
            )
        )
    return rows


def summary(rows, key):
    v = np.array([r[key] for r in rows])
    return dict(mean=float(v.mean()), std=float(v.std()), min=float(v.min()), max=float(v.max()))


def main():
    out_dir = os.path.join(ROOT, "runs", "louvain_stats")
    fig_dir = os.path.join(ROOT, "figures")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    res = {}
    for d in DATASETS:
        rows = stats_for(d)
        res[d] = dict(
            n_graphs=len(rows),
            n_seeds=N_SEEDS,
            summary={k: summary(rows, k) for k in ["n", "modularity", "n_comm", "nmi_mean", "nmi_min"]},
            per_graph=rows,
        )
        print(d, json.dumps(res[d]["summary"], indent=1))
    with open(os.path.join(out_dir, "louvain_stats.json"), "w") as f:
        json.dump(res, f, indent=1)

    colors = {"sbm": "#3366cc", "planar": "#dd7733"}
    labels = {"sbm": "SBM", "planar": "Planar"}
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    panels = [
        ("modularity", "Louvain modularity Q (seed 0)"),
        ("nmi_mean", f"Mean pairwise NMI across {N_SEEDS} Louvain seeds"),
        ("n_comm", "Number of Louvain communities (seed 0)"),
    ]
    for ax, (key, title) in zip(axes, panels):
        data = [[r[key] for r in res[d]["per_graph"]] for d in DATASETS]
        bp = ax.boxplot(data, widths=0.5, patch_artist=True, showfliers=False)
        for patch, d in zip(bp["boxes"], DATASETS):
            patch.set_facecolor(colors[d])
            patch.set_alpha(0.35)
        for i, (vals, d) in enumerate(zip(data, DATASETS)):
            x = np.random.default_rng(0).normal(i + 1, 0.06, len(vals))
            ax.scatter(x, vals, s=8, color=colors[d], alpha=0.7, zorder=3)
            m = np.mean(vals)
            ax.text(i + 1.32, m, f"mean={m:.3f}" if key != "n_comm" else f"mean={m:.1f}",
                    va="center", fontsize=8)
        ax.set_xticks([1, 2])
        ax.set_xticklabels([f"{labels[d]}\n(n_train={res[d]['n_graphs']})" for d in DATASETS])
        ax.set_xlim(0.5, 2.9)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle(
        f"Louvain on training graphs (resolution={LOUVAIN_RESOLUTION}, networkx louvain_communities)",
        fontsize=11,
    )
    fig.tight_layout()
    path = os.path.join(fig_dir, "step1_louvain.png")
    fig.savefig(path, dpi=200)
    print("saved", path)


if __name__ == "__main__":
    main()
