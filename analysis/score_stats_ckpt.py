import json
import os
import re
import sys
import warnings

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (os.path.join(ROOT, "src"), ROOT):
    sys.path.insert(0, p)
args = sys.argv[1:]
repeats = 4
bf16_only = "--bf16-only" in args
if bf16_only:
    args.remove("--bf16-only")
if "--repeats" in args:
    i = args.index("--repeats"); repeats = int(args[i + 1]); del args[i:i + 2]
dataset, experiment, out, ckpts = args[0], args[1], args[2], args[3:]

import graph_tool
import torch
from hydra import compose, initialize_config_dir

with initialize_config_dir(config_dir=os.path.join(ROOT, "configs"), version_base="1.3"):
    cfg = compose(config_name="config", overrides=[f"+experiment={experiment}", f"dataset={dataset}",
                                                    f"train.batch_size={16 if dataset == 'sbm' else 32}"])
from metrics.abstract_metrics import TrainAbstractMetricsDiscrete
from graph_discrete_flow_model import GraphDiscreteFlowModel
from models.extra_features import DummyExtraFeatures, ExtraFeatures
from analysis.visualization import NonMolecularVisualization
from datasets.spectre_dataset import SpectreGraphDataModule, SpectreDatasetInfos
from analysis.spectre_utils import PlanarSamplingMetrics, SBMSamplingMetrics
from torch_geometric.loader import DataLoader
from score_stats import compute_score_stats

dm = SpectreGraphDataModule(cfg)
sm = (SBMSamplingMetrics if dataset == "sbm" else PlanarSamplingMetrics)(dm)
infos = SpectreDatasetInfos(dm, cfg.dataset)
ef = ExtraFeatures(cfg.model.extra_features, cfg.model.rrwp_steps, dataset_info=infos)
infos.compute_input_output_dims(datamodule=dm, extra_features=ef, domain_features=DummyExtraFeatures())
model = GraphDiscreteFlowModel(cfg=cfg, dataset_infos=infos, train_metrics=TrainAbstractMetricsDiscrete(),
                               sampling_metrics=sm, visualization_tools=NonMolecularVisualization(dataset_name="x"),
                               extra_features=ef, domain_features=DummyExtraFeatures(), test_labels=None)
batches = list(DataLoader(dm.train_dataset, batch_size=cfg.train.batch_size, shuffle=False))
res = {}
for c in ckpts:
    step = int(re.search(r"step=(\d+)", c).group(1))
    model.load_state_dict(torch.load(c, map_location="cpu")["state_dict"], strict=True)
    model = model.to("cuda")
    modes = [("bf16", torch.bfloat16)] if bf16_only else [("fp32", None), ("bf16", torch.bfloat16)]
    r = {m: compute_score_stats(model, batches, autocast_dtype=d, repeats=repeats) for m, d in modes}
    if bf16_only:
        res[step] = r
        print(f"step {step}: " + " ".join(f"L{l['layer']} H {l['attn_entropy_mean']:.4f} Hn {l['attn_entropy_norm_mean']:.4f}"
                                          for l in r["bf16"]["layers"]), flush=True)
        continue
    a, b = r["fp32"], r["bf16"]
    r["loss_rel_diff"] = abs(b["loss_mean"] - a["loss_mean"]) / abs(a["loss_mean"])
    r["loss_rel_diff_max"] = max(abs(y - x) / abs(x) for x, y in zip(a["losses"], b["losses"]))
    res[step] = r
    print(f"step {step}: loss fp32 {a['loss_mean']:.5f} bf16 {b['loss_mean']:.5f} rel diff mean-loss "
          f"{100 * r['loss_rel_diff']:.3f}% (max per batch {100 * r['loss_rel_diff_max']:.3f}%, {a['n_forward']} forwards)")
    for m in ("fp32", "bf16"):
        for l in r[m]["layers"]:
            print(f"  {m} L{l['layer']}: |score| med {l['abs_median']:.4g} p99 {l['abs_p99']:.4g} max {l['abs_max']:.4g} "
                  f"entropy {l['attn_entropy_mean']:.3f} (uniform {l['log_n_valid_mean']:.3f}) nonfinite {l['nonfinite']}")
os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
json.dump(res, open(out, "w"), indent=1)
