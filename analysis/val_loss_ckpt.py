import json
import os
import re
import sys
import glob
import warnings

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tests"))
args = sys.argv[1:]
noX = "--noX" in args
if noX:
    args.remove("--noX")
ds, run, cond = args[0], args[1], args[2]
R = int(args[3]) if len(args) > 3 else 8
R_t = int(args[4]) if len(args) > 4 else 2
from _build import dense, setup_path

comm = {"A": "none", "B": "oracle", "C": "onthefly"}[cond]
bs = 16 if ds == "sbm" else 32
ov = [f"model.community={comm}", f"train.batch_size={bs}"] + (["model.extra_features=null"] if noX else [])
setup_path(ROOT)
import graph_tool
import torch
from hydra import compose, initialize_config_dir

with initialize_config_dir(config_dir=os.path.join(ROOT, "configs"), version_base="1.3"):
    cfg_small = compose(config_name="config",
                        overrides=[f"+experiment={ds}_small", f"dataset={ds}", "general.wandb=disabled"] + ov)


def _build_with_cfg(cfg):
    from metrics.abstract_metrics import TrainAbstractMetricsDiscrete
    from graph_discrete_flow_model import GraphDiscreteFlowModel
    from models.extra_features import DummyExtraFeatures, ExtraFeatures
    from analysis.visualization import NonMolecularVisualization
    from datasets.spectre_dataset import SpectreGraphDataModule, SpectreDatasetInfos
    from analysis.spectre_utils import PlanarSamplingMetrics, SBMSamplingMetrics
    dm = SpectreGraphDataModule(cfg)
    sm = (SBMSamplingMetrics if ds == "sbm" else PlanarSamplingMetrics)(dm)
    infos = SpectreDatasetInfos(dm, cfg.dataset)
    ef = (ExtraFeatures(cfg.model.extra_features, cfg.model.rrwp_steps, dataset_info=infos)
          if cfg.model.extra_features is not None else DummyExtraFeatures())
    infos.compute_input_output_dims(datamodule=dm, extra_features=ef, domain_features=DummyExtraFeatures())
    m = GraphDiscreteFlowModel(cfg=cfg, dataset_infos=infos, train_metrics=TrainAbstractMetricsDiscrete(),
                               sampling_metrics=sm, visualization_tools=NonMolecularVisualization(dataset_name="x"),
                               extra_features=ef, domain_features=DummyExtraFeatures(), test_labels=None)
    return dm, m


dm, model = _build_with_cfg(cfg_small)
from torch_geometric.loader import DataLoader

splits = {"val": list(DataLoader(dm.val_dataset, batch_size=bs, shuffle=False)),
          "train": list(DataLoader(dm.train_dataset, batch_size=bs, shuffle=False))}
T_GRID = [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95]
dev = "cuda"


@torch.no_grad()
def loss_on(batches, reps, t_fixed=None):
    model.train_loss.reset()
    for r in range(reps):
        for i, batch in enumerate(batches):
            X, E, y, node_mask = (a.to(dev) if torch.is_tensor(a) else a for a in dense(batch.to(dev)))
            torch.manual_seed(1000 * r + i)
            t = None if t_fixed is None else torch.full((X.shape[0], 1), t_fixed, device=dev)
            noisy = model.apply_noise(X, E, y, node_mask, t=t)
            if comm == "oracle":
                noisy["comm_mask"] = model.community_mask_from_E(E, node_mask)
            elif comm == "onthefly":
                noisy["comm_mask"] = model.community_mask_from_E(noisy["E_t"], node_mask)
            extra = model.compute_extra_data(noisy)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model.forward(noisy, extra, node_mask)
            model.train_loss(masked_pred_X=pred.X.float(), masked_pred_E=pred.E.float(), pred_y=pred.y.float(),
                             true_X=X, true_E=E, true_y=y, log=False)
    return float(model.train_loss.edge_loss.compute())


ckpts = sorted(glob.glob(f"{ROOT}/runs/{run}/train/checkpoints/{run}/step=*.ckpt"),
               key=lambda c: int(re.search(r"step=(\d+)", c).group(1)))
res = {"cond": cond, "noX": noX, "R": R, "R_t": R_t, "t_grid": T_GRID, "steps": {}}
model = model.to(dev).eval()
for c in ckpts:
    step = int(re.search(r"step=(\d+)", c).group(1))
    model.load_state_dict(torch.load(c, map_location="cpu")["state_dict"], strict=True)
    model = model.to(dev).eval()
    r = {}
    for sp, b in splits.items():
        r[sp] = loss_on(b, R)
        r[f"{sp}_by_t"] = [loss_on(b, R_t, t) for t in T_GRID] if sp == "val" else None
    res["steps"][step] = r
    print(f"{run} step {step}: val E_CE {r['val']:.5f} train(fixed noise) {r['train']:.5f} | val by t "
          + " ".join(f"{x:.3f}" for x in r["val_by_t"]), flush=True)
json.dump(res, open(f"{ROOT}/runs/{run}/val_loss.json", "w"), indent=1)
