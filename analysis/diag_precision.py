import json
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (os.path.join(ROOT, "src"), ROOT):
    sys.path.insert(0, p)

ckpt, dataset, experiment = sys.argv[1], sys.argv[2], sys.argv[3]
repeats = int(sys.argv[4]) if len(sys.argv) > 4 else 4
out_json = sys.argv[5] if len(sys.argv) > 5 else None

import graph_tool
import torch
from hydra import compose, initialize_config_dir

with initialize_config_dir(config_dir=os.path.join(ROOT, "configs"), version_base="1.3"):
    cfg = compose(config_name="config", overrides=[f"+experiment={experiment}", f"dataset={dataset}",
                                                    "train.batch_size=16"])

from metrics.abstract_metrics import TrainAbstractMetricsDiscrete
from graph_discrete_flow_model import GraphDiscreteFlowModel
from models.extra_features import DummyExtraFeatures, ExtraFeatures
from analysis.visualization import NonMolecularVisualization
from datasets.spectre_dataset import SpectreGraphDataModule, SpectreDatasetInfos
from analysis.spectre_utils import PlanarSamplingMetrics, SBMSamplingMetrics
import models.transformer_model as tm
from src import utils

dm = SpectreGraphDataModule(cfg)
sm = (SBMSamplingMetrics if dataset == "sbm" else PlanarSamplingMetrics)(dm)
infos = SpectreDatasetInfos(dm, cfg.dataset)
ef = ExtraFeatures(cfg.model.extra_features, cfg.model.rrwp_steps, dataset_info=infos)
infos.compute_input_output_dims(datamodule=dm, extra_features=ef, domain_features=DummyExtraFeatures())
model = GraphDiscreteFlowModel(cfg=cfg, dataset_infos=infos, train_metrics=TrainAbstractMetricsDiscrete(),
                               sampling_metrics=sm, visualization_tools=NonMolecularVisualization(dataset_name="x"),
                               extra_features=ef, domain_features=DummyExtraFeatures(), test_labels=None)
sd = torch.load(ckpt, map_location="cpu")["state_dict"]
print("load:", model.load_state_dict(sd, strict=True))
dev = torch.device("cuda")
model = model.to(dev).eval()

cur = {"layer": None}
rec = {}


def stat(name, t, valid=None):
    r = rec.setdefault((cur["layer"], name), {"max_abs": 0.0, "max_abs_valid": 0.0, "nonfinite": 0, "n": 0})
    t = t.detach().float()
    fin = torch.isfinite(t)
    r["nonfinite"] += int((~fin).sum())
    r["n"] += t.numel()
    a = torch.where(fin, t.abs(), torch.zeros_like(t))
    r["max_abs"] = max(r["max_abs"], float(a.max()))
    if valid is not None:
        r["max_abs_valid"] = max(r["max_abs_valid"], float((a * valid).max()))


layers = model.model.tf_layers
for li, layer in enumerate(layers):
    layer.register_forward_pre_hook(lambda m, a, li=li: cur.__setitem__("layer", li))
    att = layer.self_attn
    att.e_out.register_forward_hook(lambda m, a, o: (stat("eout_input", a[0], cur["emask"]), stat("eout_premask", o, cur["emask"])) and None)

    def attn_pre(m, args, kwargs):
        node_mask = kwargs["node_mask"] if "node_mask" in kwargs else args[3]
        xm = node_mask.unsqueeze(-1).float()
        cur["emask"] = (xm.unsqueeze(2) * xm.unsqueeze(1))
    att.register_forward_pre_hook(attn_pre, with_kwargs=True)
    att.register_forward_hook(lambda m, a, o: stat("newE_out_of_layer_attn", o[1], cur["emask"]))

orig_softmax = tm.masked_softmax


def softmax_spy(x, mask, **kw):
    stat("score_presoftmax", x, cur["emask"].unsqueeze(-1))
    return orig_softmax(x, mask, **kw)


tm.masked_softmax = softmax_spy
orig_assert = tm.flow_matching_utils.assert_correctly_masked
fails = {}


def soft_assert(v, m):
    try:
        orig_assert(v, m)
    except AssertionError:
        fails[cur["layer"]] = fails.get(cur["layer"], 0) + 1


tm.flow_matching_utils.assert_correctly_masked = soft_assert

batches = list(dm.train_dataloader())
print("train batches", len(batches), "graphs", sum(b.num_graphs for b in batches))
results = {}
for mode in ["fp32", "fp16", "bf16"]:
    rec.clear(); fails.clear()
    losses = []
    t0 = time.time()
    with torch.no_grad():
        for r in range(repeats):
            for bi, b in enumerate(batches):
                b = b.to(dev)
                d, nm = utils.to_dense(b.x, b.edge_index, b.edge_attr, b.batch)
                d = d.mask(nm)
                torch.manual_seed(1000 * r + bi)
                noisy = model.apply_noise(d.X, d.E, b.y, nm)
                ctx = (torch.autocast("cuda", dtype=torch.float16) if mode == "fp16" else
                       torch.autocast("cuda", dtype=torch.bfloat16) if mode == "bf16" else
                       torch.autocast("cuda", enabled=False))
                with ctx:
                    cur["layer"] = "extra"
                    extra = model.compute_extra_data(noisy)
                    stat("extra_X", extra.X); stat("extra_E", extra.E)
                    pred = model.forward(noisy, extra, nm)
                    cur["layer"] = "out"
                    stat("predE", pred.E)
                    loss = model.train_loss(masked_pred_X=pred.X, masked_pred_E=pred.E, pred_y=pred.y,
                                            true_X=d.X, true_E=d.E, true_y=b.y, log=False)
                losses.append(float(loss))
    results[mode] = {"time_s": round(time.time() - t0, 1), "assert_fail_by_layer": {str(k): v for k, v in fails.items()},
                     "loss_mean": sum(losses) / len(losses), "loss_nonfinite": sum(1 for x in losses if x != x or abs(x) == float("inf")),
                     "stats": {f"{k[0]}/{k[1]}": v for k, v in sorted(rec.items(), key=lambda kv: str(kv[0]))}}

for mode, res in results.items():
    print(f"\n== {mode}: {res['time_s']} s, loss mean {res['loss_mean']:.4f}, non-finite losses {res['loss_nonfinite']}, "
          f"assert fails {res['assert_fail_by_layer']}")
    for k, v in res["stats"].items():
        print(f"  {k:38s} max|.| {v['max_abs']:12.4g}  valid {v['max_abs_valid']:12.4g}  nonfinite {v['nonfinite']}")
if out_json:
    json.dump(results, open(out_json, "w"), indent=1)
