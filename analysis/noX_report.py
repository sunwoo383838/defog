import ast, glob, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = [("A s0", "sbm_A_s0", "#257de0"), ("A s1", "sbm_A_s1", "#7fb2ec"), ("C s0", "sbm_C_s0", "#00b894"),
        ("A noX s0", "sbm_AnoX_s0", "#6b6b6b"), ("C noX s0", "sbm_CnoX_s0", "#a0a0a0")]
def res(r):
    f = glob.glob(f"{ROOT}/runs/{r}/eval_step25000_T100_f10/test_epoch*_res_*general.txt")[0]
    return {k: ast.literal_eval(v.strip()) for k, v in (l.split(": ", 1) for l in open(f))}
R = [(n, res(r), c) for n, r, c in RUNS]
fig, axs = plt.subplots(1, 3, figsize=(11, 3.4))
for ax, (key, lab) in zip(axs, [("sbm_acc", "sbm_acc"), ("sampling/frac_unic_non_iso_valid", "V.U.N."),
                                ("average_ratio", "avg MMD ratio (lower better)")]):
    ax.bar(range(len(R)), [x[1][key][0] for x in R], yerr=[x[1][key][1] for x in R],
           color=[x[2] for x in R], capsize=3)
    ax.set_xticks(range(len(R))); ax.set_xticklabels([x[0] for x in R], rotation=30, fontsize=8)
    ax.set_title(lab, fontsize=9)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
axs[0].axhline(0.815, ls="--", color="k", lw=0.8); axs[0].text(4.4, 0.83, "real test graphs: sbm_acc 0.815", ha="right", fontsize=7)
fig.suptitle("SBM, 25k steps, 100 sampling steps, 400 samples (mean ± std over 10 folds)", fontsize=9)
fig.tight_layout(); out = f"{ROOT}/figures/sbm_noX_seed_compare.png"; fig.savefig(out, dpi=200); print("saved", out)
