import ast, glob, json, os, pickle, re, sys, warnings
warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = f"{ROOT}/runs"
EV = "eval_step25000_T100_f10"
NF = 10
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#d9d9d9"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
RUNS = {
    "A_s0": ("sbm_A_s0", "A s0", BLUE, None),
    "A_s1": ("sbm_A_s1", "A s1", "#84b9f3", None),
    "B": ("sbm_B_s0", "B oracle", ORANGE, None),
    "C": ("sbm_C_s0", "C on-the-fly", AQUA, None),
    "AnoX": ("sbm_AnoX_s0", "A noX", BLUE, "///"),
    "CnoX": ("sbm_CnoX_s0", "C noX", AQUA, "///"),
    "DnoX": ("sbm_DnoX_s0", "D noX", YELLOW, "///"),
}
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "hatch.color": "white", "hatch.linewidth": 1.2})
OUT = {}
_ref = json.load(open(f"{R}/ref_validity/ref_validity.json"))["test"]
REF_ACC, REF_ACC_SD = _ref["mean"], _ref["std"]


def style(ax, grid="y"):
    ax.grid(axis=grid, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def save(fig, name):
    p = f"{ROOT}/figures/{name}.png"
    fig.savefig(p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved", p)


def res(d):
    f = glob.glob(f"{d}/test_epoch*_res_*general.txt")
    if not f:
        return None
    return {k: ast.literal_eval(v.strip()) for k, v in (l.split(": ", 1) for l in open(f[0]))}


def se(std):
    return std / np.sqrt(NF - 1)


def available(keys, sub):
    return [k for k in keys if os.path.exists(f"{R}/{RUNS[k][0]}/{sub}")]


def fig_overall():
    keys = [k for k in ["A_s0", "A_s1", "B", "C", "AnoX", "CnoX", "DnoX"] if res(f"{R}/{RUNS[k][0]}/{EV}")]
    rr = {k: res(f"{R}/{RUNS[k][0]}/{EV}") for k in keys}
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
    out = {}
    for ax, (m, title) in zip(axs, [("sbm_acc", "sbm_acc: fraction passing the SBM test (higher is better)"),
                                    ("average_ratio", "Average MMD ratio to test set (lower is better)")]):
        x = np.arange(len(keys))
        mu = [rr[k][m][0] for k in keys]
        er = [se(rr[k][m][1]) for k in keys]
        lo, hi = sorted([rr["A_s0"][m][0], rr["A_s1"][m][0]])
        ax.axhspan(lo, hi if hi > lo else lo + 1e-9, color=BLUE, alpha=0.12, lw=0)
        ax.axhline(lo, color=BLUE, lw=0.8, ls=":"); ax.axhline(hi, color=BLUE, lw=0.8, ls=":")
        for i, k in enumerate(keys):
            ax.bar(i, mu[i], 0.7, color=RUNS[k][2], hatch=RUNS[k][3], edgecolor="white", lw=0)
            ax.errorbar(i, mu[i], yerr=er[i], color=INK, capsize=3, lw=1)
            ax.text(i, mu[i] + er[i] + (0.012 if m == "sbm_acc" else 0.6), f"{mu[i]:.3f}" if m == "sbm_acc" else f"{mu[i]:.1f}",
                    ha="center", fontsize=7, color=INK)
        if m == "sbm_acc":
            ax.axhline(REF_ACC, color=INK, ls="--", lw=0.9)
            ax.text(len(keys) - 0.5, REF_ACC + 0.01, f"real test graphs: sbm_acc {REF_ACC:.3f} ± {REF_ACC_SD:.3f}", ha="right", fontsize=7, color=INK)
            ax.text(-0.45, 0.6, f"A seed range (dotted): {lo:.3f}–{hi:.3f}", ha="left", fontsize=7, color=BLUE)
            ax.set_ylim(0, 0.9)
        else:
            ax.text(0.02, 0.95, f"A seed range (band): {lo:.2f}–{hi:.2f}", transform=ax.transAxes, ha="left", fontsize=7, color=BLUE)
        ax.set_xticks(x); ax.set_xticklabels([RUNS[k][1] for k in keys], rotation=25)
        ax.set_title(title, fontsize=9); style(ax)
        out[m] = {k: [rr[k][m][0], rr[k][m][1], se(rr[k][m][1])] for k in keys}
    fig.suptitle("SBM, final checkpoint (25k steps); 100 sampling steps, 400 samples = 40 x 10 folds; "
                 "error bar = standard error over folds; hatched = no structural extra features (noX)", fontsize=8)
    fig.tight_layout()
    save(fig, "final_overall")
    OUT["overall"] = {"metric: [mean, fold std (ddof 0), SE]": out}


def fig_bdiag():
    fig, axs = plt.subplots(1, 4, figsize=(14, 3.4), gridspec_kw={"width_ratios": [1, 1, 1, 1.5]})
    out = {}
    ms = [("oracle", "oracle\n(as trained)"), ("onthefly", "on-the-fly"), ("none", "none")]
    v = [res(f"{R}/sbm_B_s0/diag_sample_{m}_step25000_T100_f10")["sbm_acc"] for m, _ in ms]
    ax = axs[0]
    for i, (val, (m, lab)) in enumerate(zip(v, ms)):
        ax.bar(i, val[0], 0.65, color=ORANGE, alpha=[1, 0.6, 0.35][i], lw=0)
        ax.errorbar(i, val[0], yerr=se(val[1]), color=INK, capsize=3, lw=1)
        ax.text(i, val[0] + se(val[1]) + 0.015, f"{val[0]:.3f}", ha="center", fontsize=7)
    a0 = res(f"{R}/sbm_A_s0/{EV}")["sbm_acc"][0]
    ax.axhline(a0, color=BLUE, ls=":", lw=1); ax.text(2.4, a0 + 0.015, f"A s0 {a0:.3f}", ha="right", fontsize=7, color=BLUE)
    ax.set_xticks(range(3)); ax.set_xticklabels([l for _, l in ms]); ax.set_ylim(0, 0.5)
    ax.set_title("(a) B checkpoint: sbm_acc by\nsampling-time mask", fontsize=9); style(ax)
    out["sbm_acc_by_mask"] = {m: val for (m, _), val in zip(ms, v)}
    gs = json.load(open(f"{R}/graph_stats/sbm_s0.json"))
    groups = [("train", "train graphs", MUTED), ("A", "A s0", BLUE), ("B", "B oracle", ORANGE), ("C", "C on-the-fly", AQUA)]
    for ax, key, title in [(axs[1], "intra", "(b) edge density inside blocks"),
                           (axs[2], "inter", "(c) edge density between blocks")]:
        for i, (g, lab, c) in enumerate(groups):
            mu, sd = gs[g][key]
            ax.bar(i, mu, 0.65, color=c, lw=0)
            ax.text(i, mu * 1.02 + (0.004 if key == "inter" else 0.01), f"{mu:.3f}", ha="center", fontsize=7)
        ax.set_xticks(range(4)); ax.set_xticklabels([l for _, l, _ in groups], rotation=25)
        ax.set_ylim(0, max(gs[g][key][0] for g, _, _ in groups) * 1.18)
        ax.set_title(title, fontsize=9); style(ax)
        out[key] = {g: gs[g][key] for g, _, _ in groups}
    axs[1].set_ylabel("mean over graphs")
    ax = axs[3]
    for k in ["A_s0", "B", "C"]:
        vl = json.load(open(f"{R}/{RUNS[k][0]}/val_loss.json"))
        y = vl["steps"]["25000"]["val_by_t"]
        wide = k == "A_s0"
        ax.plot(vl["t_grid"], y, "o-", color=RUNS[k][2], lw=5 if wide else 2, ms=7 if wide else 4, alpha=0.45 if wide else 1,
                label=f"{RUNS[k][1]} (mean {vl['steps']['25000']['val']:.4f})")
        out.setdefault("val_by_t", {})[k] = {"t": vl["t_grid"], "loss": y}
    ax.set_xlabel("t (0 = noise, 1 = clean), bin centre"); ax.set_ylabel("validation edge CE")
    ax.set_title("(d) validation loss by t, 25k checkpoints\n(A and C coincide)", fontsize=9); ax.legend(frameon=False, fontsize=7)
    style(ax, "both")
    fig.suptitle("SBM seed 0: oracle condition B diagnostics (100 sampling steps, 400 samples; error bar = SE over 10 folds)", fontsize=9)
    fig.tight_layout()
    save(fig, "final_B_diagnostics")
    OUT["bdiag"] = out


def fig_nmi():
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    out = {}
    for ds, c, lab in [("sbm", BLUE, "SBM"), ("planar", ORANGE, "Planar")]:
        d = json.load(open(f"{R}/nmi_vs_t/{ds}.json"))
        t = [float(x) for x in d["t_grid"]]
        mu = np.array([d["res"][str(x) if str(x) in d["res"] else f"{x}"]["nmi"][0] for x in d["t_grid"]])
        sd = np.array([d["res"][str(x) if str(x) in d["res"] else f"{x}"]["nmi"][1] for x in d["t_grid"]])
        ax.fill_between(t, mu - sd, np.minimum(mu + sd, 1), color=c, alpha=0.15, lw=0)
        ax.plot(t, mu, "o-", color=c, lw=2, ms=4, label=lab)
        out[ds] = {"t": t, "nmi_mean": mu.tolist(), "nmi_std": sd.tolist()}
    ax.set_xlabel("t (0 = noise, 1 = clean)"); ax.set_ylabel("NMI(on-the-fly partition of G_t, oracle partition)")
    ax.set_ylim(0, 1.02); ax.legend(frameon=False)
    ax.set_title("Louvain on the noisy graph vs on the clean graph\n(training graphs, mean ± std)", fontsize=9)
    style(ax, "both"); fig.tight_layout()
    save(fig, "final_nmi_vs_t")
    OUT["nmi"] = out


def last_stats(run):
    return [json.loads(l) for l in open(f"{R}/{run}/train/score_stats.jsonl")][-1]


def fig_bias():
    import torch
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
    out = {"bias": {}, "entropy": {}}
    ax = axs[0]
    bk = ["B", "C", "CnoX"]
    for j, k in enumerate(bk):
        sd = torch.load(f"{R}/{RUNS[k][0]}/train/checkpoints/{RUNS[k][0]}/step=25000.ckpt", map_location="cpu",
                        weights_only=False)["state_dict"]
        ks = sorted(x for x in sd if x.endswith("b_same"))
        diffs = [(sd[x] - sd[x.replace("b_same", "b_diff")]).float().numpy() for x in ks]
        out["bias"][k] = [d.tolist() for d in diffs]
        for L, d in enumerate(diffs):
            xpos = L + (j - 1) * 0.25
            ax.bar(xpos, d.mean(), 0.23, color=RUNS[k][2], hatch=RUNS[k][3], edgecolor="white", lw=0,
                   label=RUNS[k][1] if L == 0 else None)
            ax.scatter(np.full(len(d), xpos), d, s=12, color=INK, zorder=3, lw=0)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xticks(range(4)); ax.set_xticklabels([f"layer {i}" for i in range(4)])
    ax.set_ylabel("b_same − b_diff (bar: head mean, dots: 4 heads)")
    ax.set_title("Learned community bias at 25k (= 2·b_same, since b_diff = −b_same)", fontsize=9)
    ax.legend(frameon=False, fontsize=7); style(ax)
    ax = axs[1]
    ek = [k for k in ["A_s0", "B", "C", "AnoX", "CnoX", "DnoX"] if os.path.exists(f"{R}/{RUNS[k][0]}/train/score_stats.jsonl")]
    for j, k in enumerate(ek):
        if k == "A_s0":
            L = json.load(open(f"{R}/sbm_A_s0/score_stats_norm_entropy.json"))["25000"]["bf16"]["layers"]
        else:
            s = last_stats(RUNS[k][0])
            if s["step"] != 25000:
                continue
            L = s["layers"]
        y = [l["attn_entropy_norm_mean"] for l in L]
        out["entropy"][k] = y
        ax.plot(range(4), y, "o-", color=RUNS[k][2], lw=2, ms=5, ls="--" if RUNS[k][3] else "-",
                mfc="white" if RUNS[k][3] else RUNS[k][2], label=RUNS[k][1])
    ax.set_xticks(range(4)); ax.set_xticklabels([f"layer {i}" for i in range(4)])
    ax.set_ylabel("attention entropy / ln(#nodes)  (1 = uniform)")
    ax.set_title("Normalised attention entropy at 25k (training batches)", fontsize=9)
    ax.legend(frameon=False, fontsize=7, ncol=2); style(ax, "both")
    fig.tight_layout()
    save(fig, "final_bias_entropy")
    OUT["bias_entropy"] = out


def train_curve(run):
    ce = [float(m.group(1)) for m in re.finditer(r"Epoch \d+: X_CE: [-\d.]+ -- E_CE: ([\d.]+)", open(f"{R}/{run}/train/train.log").read())]
    return np.array(ce)


def fig_loss():
    keys = [k for k in ["A_s0", "C", "AnoX", "CnoX", "DnoX"] if os.path.exists(f"{R}/{RUNS[k][0]}/train/train.log")]
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    out = {}
    W = 50
    for k in keys:
        ce = train_curve(RUNS[k][0])
        if len(ce) < 3125 and k != "DnoX" or len(ce) < W:
            continue
        sm = np.convolve(ce, np.ones(W) / W, mode="valid")
        steps = (np.arange(len(sm)) + W) * 8
        wide = k in ("A_s0", "AnoX")
        ax.plot(steps, sm, color=RUNS[k][2], lw=5 if wide else 1.6, alpha=0.45 if wide else 1,
                ls="--" if (RUNS[k][3] and not wide) else "-", label=RUNS[k][1] + (" (noX, wide)" if k == "AnoX" else ""))
        out[k] = {"epochs": len(ce), "last50_mean": float(ce[-50:].mean()),
                  "at5k_mean_epochs_600_625": float(ce[600:625].mean()) if len(ce) >= 625 else None}
    ax.set_xlabel("training step"); ax.set_ylabel("training edge CE (per epoch, 50-epoch moving mean)")
    ax.set_title("SBM training loss (seed 0). A/C and A noX/C noX coincide: logged per-epoch loss\n"
                 "identical to 3 decimals in 2975/3125 (A, C) and 3119/3125 (A noX, C noX) epochs", fontsize=8)
    ax.legend(frameon=False, fontsize=8); style(ax, "both"); fig.tight_layout()
    save(fig, "final_train_loss")
    OUT["loss"] = out


def fig_samples():
    import torch
    import networkx as nx
    from community.louvain import louvain_labels
    rows = [("test", None, "real test graphs")]
    for k in ["A_s0", "B", "C", "AnoX", "CnoX", "DnoX"]:
        p = f"{R}/{RUNS[k][0]}/{EV}/generated_samples_rank0.pkl"
        if os.path.exists(p):
            rows.append((k, p, RUNS[k][1]))
    pal = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
    fig, axs = plt.subplots(len(rows), 6, figsize=(12, 2.0 * len(rows)))
    for r, (k, p, lab) in enumerate(rows):
        if p is None:
            adjs = [a.numpy() > 0 for a in torch.load(f"{ROOT}/data/sbm/raw/test.pt")][:6]
        else:
            adjs = [np.asarray(E) > 0 for _, E in pickle.load(open(p, "rb"))[:6]]
        for c, A in enumerate(adjs):
            ax = axs[r, c]
            G = nx.from_numpy_array(A.astype(int))
            lab_ = louvain_labels(A)
            uniq = {l: i for i, l in enumerate(sorted(set(lab_), key=lambda l: -np.sum(lab_ == l)))}
            cols = [pal[uniq[l]] if uniq[l] < len(pal) else MUTED for l in lab_]
            pos = nx.spring_layout(G, seed=0, iterations=100)
            nx.draw_networkx_edges(G, pos, ax=ax, width=0.2, edge_color=MUTED, alpha=0.5)
            nx.draw_networkx_nodes(G, pos, ax=ax, node_size=5, node_color=cols, linewidths=0)
            ax.set_axis_off()
            ax.set_title(f"n={A.shape[0]}, m={int(A.sum() // 2)}", fontsize=7, color=MUTED)
        axs[r, 0].text(-0.15, 0.5, lab, transform=axs[r, 0].transAxes, rotation=90, va="center", ha="center", fontsize=9)
    fig.suptitle("SBM: first 6 graphs of each set (no selection); node colour = Louvain community (largest first)", fontsize=9)
    fig.tight_layout()
    save(fig, "final_samples")


FIGS = {"overall": fig_overall, "bdiag": fig_bdiag, "nmi": fig_nmi, "bias": fig_bias, "loss": fig_loss, "samples": fig_samples}
if __name__ == "__main__":
    for f in (sys.argv[1:] or FIGS):
        FIGS[f]()
    p = f"{R}/final_figures.json"
    old = json.load(open(p)) if os.path.exists(p) else {}
    old.update(OUT)
    json.dump(old, open(p, "w"), indent=1)
