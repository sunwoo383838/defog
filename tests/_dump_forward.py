import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _build import build, first_batches, dense

root, dataset, out = sys.argv[1], sys.argv[2], sys.argv[3]
cfg, dm, model = build(root, dataset, sys.argv[4:])

import torch

torch.use_deterministic_algorithms(True)
res = {"init": {k: v.clone() for k, v in model.state_dict().items()}}

model.train()
opt = model.configure_optimizers()
for bi, batch in enumerate(first_batches(dm, 2)):
    X, E, y, node_mask = dense(batch)
    torch.manual_seed(100 + bi)
    noisy = model.apply_noise(X, E, y, node_mask)
    extra = model.compute_extra_data(noisy)
    pred = model.forward(noisy, extra, node_mask)
    loss = model.train_loss(
        masked_pred_X=pred.X, masked_pred_E=pred.E, pred_y=pred.y,
        true_X=X, true_E=E, true_y=y, log=False,
    )
    res[f"b{bi}_t"] = noisy["t"].clone()
    res[f"b{bi}_E_t"] = noisy["E_t"].clone()
    res[f"b{bi}_predX"] = pred.X.detach().clone()
    res[f"b{bi}_predE"] = pred.E.detach().clone()
    res[f"b{bi}_loss"] = loss.detach().clone()
    opt.zero_grad()
    loss.backward()
    opt.step()
res["after_2_steps"] = {k: v.detach().clone() for k, v in model.state_dict().items()}

model.eval()
cfg.sample.sample_steps = 20
model.sample_T = 20
torch.manual_seed(7)
samples, _ = model.sample_batch(
    0, 4, keep_chain=0, number_chain_steps=1, save_final=0, save_visualization=False
)
res["samples"] = [(a.clone(), b.clone()) for a, b in samples]
torch.save(res, out)
print("saved", out)
