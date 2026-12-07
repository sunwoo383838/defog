import json
import os
import sys

import numpy as np
import torch
from sklearn.metrics import normalized_mutual_info_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from community.louvain import louvain_labels

K = 10
DATASETS = ["sbm", "planar"]


def run(name, rng):
    adjs = torch.load(os.path.join(ROOT, "data", name, "raw", "train.pt"))
    per_graph = []
    for adj in adjs:
        A = adj.numpy() > 0
        n = A.shape[0]
        base = louvain_labels(A)
        nmis, ncomm = [], []
        for _ in range(K):
            p = rng.permutation(n)
            lab_p = louvain_labels(A[np.ix_(p, p)])
            back = np.empty(n, dtype=lab_p.dtype)
            back[p] = lab_p
            nmis.append(normalized_mutual_info_score(base, back))
            ncomm.append(len(np.unique(back)))
        per_graph.append(dict(
            n=int(n), nmi_mean=float(np.mean(nmis)), nmi_min=float(np.min(nmis)),
            frac_identical=float(np.mean(np.isclose(nmis, 1.0))),
            n_comm_orig=int(len(np.unique(base))), n_comm_perm_mean=float(np.mean(ncomm)),
        ))
    return per_graph


def summ(rows, k):
    v = np.array([r[k] for r in rows])
    return dict(mean=float(v.mean()), std=float(v.std()), min=float(v.min()), max=float(v.max()))


def main():
    rng = np.random.default_rng(0)
    out = os.path.join(ROOT, "runs", "louvain_perm_nmi")
    os.makedirs(out, exist_ok=True)
    res = {}
    for d in DATASETS:
        rows = run(d, rng)
        res[d] = dict(n_graphs=len(rows), n_perms=K,
                      summary={k: summ(rows, k) for k in
                               ["nmi_mean", "nmi_min", "frac_identical", "n_comm_orig", "n_comm_perm_mean"]},
                      per_graph=rows)
        s = res[d]["summary"]
        print(f"{d}: NMI(orig, permuted) mean {s['nmi_mean']['mean']:.3f} ± {s['nmi_mean']['std']:.3f}, "
              f"worst graph-min {s['nmi_min']['min']:.3f}, identical partitions "
              f"{100 * s['frac_identical']['mean']:.1f}%")
    with open(os.path.join(out, "louvain_perm_nmi.json"), "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
