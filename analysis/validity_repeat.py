import json, os, pickle, sys, time
import numpy as np
import networkx as nx
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import graph_tool
import concurrent.futures
from analysis.spectre_utils import is_sbm_graph

ev = sys.argv[1]
R = int(sys.argv[2]) if len(sys.argv) > 2 else 5
fold = int(sys.argv[3]) if len(sys.argv) > 3 else 40
samples = pickle.load(open(os.path.join(ev, "generated_samples_rank0.pkl"), "rb"))
G = [nx.from_numpy_array(e.bool().cpu().numpy() if hasattr(e, "cpu") else np.asarray(e, bool))
     for _, e in samples]
n = len(G)
verdicts = np.zeros((R, n), bool)
t0 = time.time()
for r in range(R):
    with concurrent.futures.ThreadPoolExecutor() as ex:
        verdicts[r] = list(ex.map(lambda g: bool(is_sbm_graph(g, 0.3, 0.005, True, 100)), G))
    print(f"repeat {r}: validity over {n} = {verdicts[r].mean():.4f}  ({time.time()-t0:.0f}s)", flush=True)
overall = verdicts.mean(1)
folds = verdicts[:, : (n // fold) * fold].reshape(R, n // fold, fold).mean(2)
p = verdicts.mean(0)
res = dict(
    eval_dir=ev, n_graphs=n, repeats=R, fold=fold,
    validity_per_repeat=overall.tolist(),
    validity_mean=float(overall.mean()), validity_std_across_repeats=float(overall.std()),
    validity_min=float(overall.min()), validity_max=float(overall.max()),
    fold_validity=folds.tolist(),
    fold_std_within_repeat_mean=float(folds.std(1).mean()),
    per_graph=dict(always_valid=int((p == 1).sum()), never_valid=int((p == 0).sum()),
                   flipping=int(((p > 0) & (p < 1)).sum())),
    seconds=time.time() - t0,
)
json.dump(res, open(os.path.join(ev, "validity_repeat.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "fold_validity"}, indent=1))
