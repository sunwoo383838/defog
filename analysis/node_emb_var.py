import json, os, sys, warnings
warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (os.path.join(ROOT, "src"), ROOT):
    sys.path.insert(0, p)
import graph_tool
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from hydra import compose, initialize_config_dir

RUNS = [("A", "sbm_A_s0", "none", "rrwp"), ("AnoX", "sbm_AnoX_s0", "none", None),
        ("CnoX", "sbm_CnoX_s0", "onthefly", None)]
TS = [0.1, 0.5, 0.9]
STEP = 25000


def build(comm, xf):
    ov = ["+experiment=sbm_small", "dataset=sbm", "train.batch_size=16", f"model.community={comm}"]
    if xf is None:
        ov.append("model.extra_features=null")
    with initialize_config_dir(config_dir=os.path.join(ROOT, "configs"), version_base="1.3"):
        cfg = compose(config_name="config", overrides=ov)
    from metrics.abstract_metrics import TrainAbstractMetricsDiscrete
    from graph_discrete_flow_model import GraphDiscreteFlowModel
    from models.extra_features import DummyExtraFeatures, ExtraFeatures
    from analysis.visualization import NonMolecularVisualization
    from datasets.spectre_dataset import SpectreGraphDataModule, SpectreDatasetInfos
    from analysis.spectre_utils import SBMSamplingMetrics
    dm = SpectreGraphDataModule(cfg)
    infos = SpectreDatasetInfos(dm, cfg.dataset)
    ef = (ExtraFeatures(cfg.model.extra_features, cfg.model.rrwp_steps, dataset_info=infos)
          if cfg.model.extra_features is not None else DummyExtraFeatures())
    infos.compute_input_output_dims(datamodule=dm, extra_features=ef, domain_features=DummyExtraFeatures())
    m = GraphDiscreteFlowModel(cfg=cfg, dataset_infos=infos, train_metrics=TrainAbstractMetricsDiscrete(),
                               sampling_metrics=SBMSamplingMetrics(dm), visualization_tools=NonMolecularVisualization(dataset_name="x"),
                               extra_features=ef, domain_features=DummyExtraFeatures(), test_labels=None)
    return m, dm


def stats(X, nm):
    out = []
    for g in range(X.shape[0]):
        x = X[g][nm[g]].double()
        var = x.var(dim=0, unbiased=False).mean()
        ms = (x ** 2).mean(dim=0).mean()
        xn = torch.nn.functional.normalize(x, dim=1)
        c = xn @ xn.T
        k = x.shape[0]
        cos = (c.sum() - c.diagonal().sum()) / (k * (k - 1))
        out.append((float(var), float(var / ms.clamp_min(1e-30)), float(cos)))
    return out


def main():
    from torch_geometric.loader import DataLoader
    import utils
    res = {}
    for name, run, comm, xf in RUNS:
        model, dm = build(comm, xf)
        ck = f"{ROOT}/runs/{run}/train/checkpoints/{run}/step={STEP}.ckpt"
        model.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False)["state_dict"], strict=True)
        model = model.to("cuda").eval()
        rec = {}
        hooks = [model.model.mlp_in_X.register_forward_hook(lambda m, i, o: rec.__setitem__("in", o))]
        for li, layer in enumerate(model.model.tf_layers):
            hooks.append(layer.register_forward_hook(lambda m, i, o, li=li: rec.__setitem__(f"L{li}", o[0])))
        batches = list(DataLoader(dm.train_dataset, batch_size=16, shuffle=False))
        res[name] = {}
        for t in TS:
            acc = {}
            for bi, b in enumerate(batches):
                b = b.to("cuda")
                d, nm = utils.to_dense(b.x, b.edge_index, b.edge_attr, b.batch)
                d = d.mask(nm)
                torch.manual_seed(1000 * bi + int(t * 100))
                with torch.no_grad():
                    tt = torch.full((d.X.shape[0], 1), t, device="cuda")
                    noisy = model.apply_noise(d.X, d.E, b.y, nm, t=tt)
                    if model.community != "none":
                        noisy["comm_mask"] = model.community_mask_from_E(noisy["E_t"], nm)
                    extra = model.compute_extra_data(noisy)
                    model.forward(noisy, extra, nm)
                for k, X in rec.items():
                    acc.setdefault(k, []).extend(stats(X.float(), nm))
            res[name][str(t)] = {k: {"var": sum(v[0] for v in a) / len(a), "rel": sum(v[1] for v in a) / len(a),
                                     "cos": sum(v[2] for v in a) / len(a), "n_graphs": len(a)}
                                 for k, a in acc.items()}
            print(name, t, " ".join(f"{k} var {v['var']:.3g} rel {v['rel']:.3g} cos {v['cos']:.4f}"
                                     for k, v in res[name][str(t)].items()), flush=True)
        for h in hooks:
            h.remove()
        del model
        torch.cuda.empty_cache()
    os.makedirs(f"{ROOT}/runs/node_emb_var", exist_ok=True)
    json.dump(res, open(f"{ROOT}/runs/node_emb_var/sbm.json", "w"), indent=1)

    layers = ["in", "L0", "L1", "L2", "L3"]
    col = {"A": "#257de0", "AnoX": "#6b6b6b", "CnoX": "#00b894"}
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
    for ax, t in zip(axs, TS):
        for name in res:
            ax.plot(range(len(layers)), [max(res[name][str(t)][l]["rel"], 1e-12) for l in layers], "o-",
                    color=col[name], label=name)
        ax.set_yscale("log"); ax.set_xticks(range(len(layers))); ax.set_xticklabels(["input MLP", "L0", "L1", "L2", "L3"])
        ax.set_title(f"t = {t}", fontsize=9); ax.grid(color="#d9d9d9", lw=0.6)
        for s in ("top", "right"): ax.spines[s].set_visible(False)
    axs[0].set_ylabel("within-graph node variance / mean square")
    axs[0].legend(frameon=False, fontsize=8)
    fig.suptitle("SBM node embeddings X after each layer (25k checkpoints, 128 training graphs, fp32)", fontsize=9)
    fig.tight_layout(); fig.savefig(f"{ROOT}/figures/sbm_node_emb_var.png", dpi=200)
    print("saved figures/sbm_node_emb_var.png")


if __name__ == "__main__":
    main()
