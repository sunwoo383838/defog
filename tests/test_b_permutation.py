import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _build import build, first_batches, dense

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ATOL = 1e-4


def _perm_index(node_mask, gen):
    bs, n = node_mask.shape
    P = torch.arange(n).repeat(bs, 1)
    for b in range(bs):
        k = int(node_mask[b].sum())
        P[b, :k] = torch.randperm(k, generator=gen)
    return P


def _pn(T, P):
    return torch.stack([T[b, P[b]] for b in range(T.shape[0])])


def _pe(T, P):
    return torch.stack([T[b][P[b]][:, P[b]] for b in range(T.shape[0])])


def check(dataset, mode):
    cfg, dm, model = build(ROOT, dataset, [f"model.community={mode}"])
    model.eval()
    gen = torch.Generator().manual_seed(0)
    if model.use_comm_bias:
        for layer in model.model.tf_layers:
            att = layer.self_attn
            att.b_same.data = torch.randn(att.b_same.shape, generator=gen) * 2
            att.b_diff.data = torch.randn(att.b_diff.shape, generator=gen) * 2
    worst = 0.0
    ctrl = []
    with torch.no_grad():
        for bi, batch in enumerate(first_batches(dm, 2)):
            X, E, y, node_mask = dense(batch)
            torch.manual_seed(bi)
            noisy = model.apply_noise(X, E, y, node_mask)
            if mode != "none":
                src = E if mode == "oracle" else noisy["E_t"]
                noisy["comm_mask"] = model.community_mask_from_E(src, node_mask)
                assert noisy["comm_mask"].sum() > node_mask.sum(), "mask is trivial"
            P = _perm_index(node_mask, gen)
            noisy_p = dict(noisy)
            noisy_p["X_t"] = _pn(noisy["X_t"], P)
            noisy_p["E_t"] = _pe(noisy["E_t"], P)
            if mode != "none":
                noisy_p["comm_mask"] = _pe(noisy["comm_mask"], P)

            pred = model.forward(noisy, model.compute_extra_data(noisy), node_mask)
            pred_p = model.forward(noisy_p, model.compute_extra_data(noisy_p), node_mask)

            dX = (pred_p.X - _pn(pred.X, P)).abs().max().item()
            dE = (pred_p.E - _pe(pred.E, P)).abs().max().item()
            dy = (pred_p.y - pred.y).abs().max().item() if pred.y.numel() else 0.0
            moved = (pred_p.E - pred.E).abs().max().item()
            assert moved > 1e-2, "permutation did not change raw output; test is vacuous"
            worst = max(worst, dX, dE, dy)
            assert dX < ATOL and dE < ATOL and dy < ATOL, (dataset, mode, bi, dX, dE, dy)
            if mode != "none":
                noisy_bad = dict(noisy_p, comm_mask=noisy["comm_mask"])
                pred_bad = model.forward(noisy_bad, model.compute_extra_data(noisy_bad), node_mask)
                bad = max((pred_bad.X - _pn(pred.X, P)).abs().max().item(),
                          (pred_bad.E - _pe(pred.E, P)).abs().max().item())
                assert bad > 1e-5, f"mask had no effect ({bad:.2e})"
                ctrl.append(bad)
    print(f"[b] {dataset:6s} {mode:8s}: equivariant (max |diff| {worst:.2e})"
          + (f"; unpermuted-mask control |diff| {min(ctrl):.2e}" if ctrl else ""))


def test_b_all():
    for ds in ("sbm", "planar"):
        for mode in ("none", "oracle", "onthefly", "feature"):
            check(ds, mode)


if __name__ == "__main__":
    test_b_all()
    print("test (b) PASSED")
