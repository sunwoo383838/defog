import json, os, sys
import numpy as np
import torch
import networkx as nx
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import graph_tool
from analysis.spectre_utils import eval_acc_sbm_graph

R = int(sys.argv[1]) if len(sys.argv) > 1 else 5
res = {}
for split in ["train", "val", "test"]:
    adjs = torch.load(os.path.join(ROOT, "data", "sbm", "raw", f"{split}.pt"))
    G = [nx.from_numpy_array(a.numpy()) for a in adjs]
    accs = [float(eval_acc_sbm_graph(G, refinement_steps=100, strict=True)) for _ in range(R)]
    res[split] = dict(n_graphs=len(G), repeats=accs, mean=float(np.mean(accs)), std=float(np.std(accs)))
    print(split, len(G), f"{np.mean(accs):.4f} ± {np.std(accs):.4f}", accs, flush=True)
os.makedirs(os.path.join(ROOT, "runs", "ref_validity"), exist_ok=True)
json.dump(res, open(os.path.join(ROOT, "runs", "ref_validity", "ref_validity.json"), "w"), indent=1)
