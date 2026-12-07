import json
import os
import sys
import warnings

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tests"))
from _build import build, dense

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import adjusted_rand_score as ari
from sklearn.metrics import normalized_mutual_info_score as nmi

ds = sys.argv[1]
R = int(sys.argv[2]) if len(sys.argv) > 2 else 3
_, dm, model = build(ROOT, ds, ["model.community=onthefly"])
from community.louvain import batch_labels

T_GRID = [0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0]
dE = model.dataset_info.output_dims["E"]
torch.manual_seed(0)
acc = {t: {"nmi": [], "ari": [], "single": [], "edge_kept": [], "edge_false": [], "ncomm": [], "ncomm_oracle": []}
       for t in T_GRID}
for batch in dm.train_dataloader():
    X, E, y, node_mask = dense(batch)
    ks = node_mask.sum(1).tolist()
    clean = (E[..., :dE].argmax(-1) > 0).numpy()
    lab_or = batch_labels(clean, ks, model.louvain_seed, model.louvain_resolution)
    for t in T_GRID:
        for _ in range(R):
            noisy = model.apply_noise(X, E, y, node_mask, t=torch.full((X.shape[0], 1), t))
            Et = noisy["E_t"][..., :dE].argmax(-1)
            Et = Et * (node_mask.unsqueeze(1) & node_mask.unsqueeze(2))
            At = (Et > 0).numpy()
            lab_t = batch_labels(At, ks, model.louvain_seed, model.louvain_resolution)
            for b, k in enumerate(ks):
                lo, lt = lab_or[b], lab_t[b]
                a, c = At[b, :k, :k], clean[b, :k, :k]
                u, cnt = np.unique(lt, return_counts=True)
                acc[t]["nmi"].append(nmi(lo, lt))
                acc[t]["ari"].append(ari(lo, lt))
                acc[t]["single"].append(float(cnt[np.searchsorted(u, lt)].__eq__(1).mean()))
                acc[t]["edge_kept"].append(float((a & c).sum() / max(c.sum(), 1)))
                acc[t]["edge_false"].append(float((a & ~c).sum() / max(a.sum(), 1)))
                acc[t]["ncomm"].append(int((cnt > 1).sum()))
                uo, co = np.unique(lo, return_counts=True)
                acc[t]["ncomm_oracle"].append(int((co > 1).sum()))
    print("batch done", flush=True)

out = {str(t): {k: [float(np.mean(v)), float(np.std(v))] for k, v in d.items()} | {"n": len(d["nmi"])}
       for t, d in acc.items()}
os.makedirs(os.path.join(ROOT, "runs/nmi_vs_t"), exist_ok=True)
json.dump({"ds": ds, "R": R, "t_grid": T_GRID, "res": out,
           "note": "t=0 noise, t=1 clean; NMI vs Louvain of the clean graph"},
          open(os.path.join(ROOT, f"runs/nmi_vs_t/{ds}.json"), "w"), indent=1)
for t in T_GRID:
    o = out[str(t)]
    print(f"t={t:.2f} NMI {o['nmi'][0]:.3f}±{o['nmi'][1]:.3f} ARI {o['ari'][0]:.3f} singleton {o['single'][0]:.3f} "
          f"edges kept {o['edge_kept'][0]:.3f} false {o['edge_false'][0]:.3f} "
          f"#comm {o['ncomm'][0]:.1f} (oracle {o['ncomm_oracle'][0]:.1f})")

INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#d9d9d9"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
ts = np.array(T_GRID)
def band(ax, key, col, lab):
    m = np.array([out[str(t)][key][0] for t in T_GRID]); s = np.array([out[str(t)][key][1] for t in T_GRID])
    ax.plot(ts, m, "-o", ms=3, color=col, label=lab); ax.fill_between(ts, m - s, m + s, color=col, alpha=0.15, lw=0)
band(axes[0], "nmi", "#00b894", "NMI(on-the-fly, oracle)")
band(axes[0], "ari", "#257de0", "ARI (chance-corrected)")
axes[0].text(0.02, 0.02, "all-singleton partition: NMI > 0, ARI = 0", transform=axes[0].transAxes, fontsize=7, color=MUTED)
axes[0].set_ylim(-0.02, 1.02); axes[0].set_title("Partition agreement with clean-graph Louvain")
band(axes[1], "single", "#f47230", "singleton-node fraction")
band(axes[1], "edge_kept", "#257de0", "fraction of clean edges present in G_t")
band(axes[1], "edge_false", "#6b6b6b", "fraction of G_t edges not in clean graph")
axes[1].set_ylim(-0.02, 1.02); axes[1].set_title("Noisy graph G_t")
band(axes[2], "ncomm", "#00b894", "on-the-fly")
m_or = np.mean([out[str(t)]["ncomm_oracle"][0] for t in T_GRID])
axes[2].axhline(m_or, color=INK, ls="--", lw=1, label=f"oracle ({m_or:.1f})")
axes[2].set_title("Communities with >1 node")
for ax in axes:
    ax.set_xlabel("t  (0 = noise, 1 = clean)"); ax.grid(color=GRID, lw=0.6); ax.legend(frameon=False, fontsize=8)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
fig.suptitle(f"{ds.upper()} training graphs: on-the-fly Louvain on G_t vs oracle "
             f"(mean ± std over graphs x {R} noise draws)")
fig.tight_layout()
fig.savefig(os.path.join(ROOT, f"figures/{ds}_nmi_vs_t.png"), dpi=200)
print("saved", f"figures/{ds}_nmi_vs_t.png")
