import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _build import build, dense

import networkx as nx
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def check(dataset):
    _, dm, onthefly = build(ROOT, dataset, ["model.community=onthefly"])
    _, _, oracle = build(ROOT, dataset, ["model.community=oracle"])

    oracle._build_oracle_bank()
    bank = {}
    for G in oracle.sampling_metrics.train_graphs:
        A = nx.to_numpy_array(G, nodelist=sorted(G.nodes())) > 0
        bank[A.tobytes() + bytes(str(A.shape), "ascii")] = A
    n_bank = sum(len(v) for v in oracle._oracle_bank.values())
    assert n_bank == len(oracle.sampling_metrics.train_graphs)
    from community.louvain import labels_list_to_mask, louvain_labels

    n_graphs = n_nontrivial = 0
    for batch in dm.train_dataloader():
        X, E, y, node_mask = dense(batch)

        t1 = torch.ones(X.shape[0], 1)
        torch.manual_seed(0)
        noisy = onthefly.apply_noise(X, E, y, node_mask, t=t1)
        assert torch.equal(noisy["E_t"].argmax(-1), E.argmax(-1)), "E_t != E at t=1"
        M_on = onthefly.community_mask_from_E(noisy["E_t"], node_mask)
        M_or = oracle.community_mask_from_E(E, node_mask)
        assert torch.equal(M_on, M_or), "training: onthefly(t=1) != oracle"

        for b in range(X.shape[0]):
            k = int(node_mask[b].sum())
            A = (E[b, :k, :k].argmax(-1) > 0).numpy()
            key = A.tobytes() + bytes(str(A.shape), "ascii")
            assert key in bank, "dense train graph not found (with same node order) in train_graphs"
            lab_bank = louvain_labels(bank[key], oracle.louvain_seed, oracle.louvain_resolution)
            assert any(np.array_equal(lab_bank, l) for l in oracle._oracle_bank[k])
            M_bank = labels_list_to_mask([lab_bank], k, "cpu")[0]
            assert torch.equal(M_on[b, :k, :k], M_bank), "bank mask != onthefly mask"
            n_graphs += 1
            n_nontrivial += int(M_bank.sum() > k)

        captured = {}
        orig_forward = onthefly.forward

        def spy(noisy_data, extra_data, nm):
            captured["M"] = noisy_data["comm_mask"]
            return orig_forward(noisy_data, extra_data, nm)

        onthefly.forward = spy
        with torch.no_grad():
            onthefly.sample_p_zs_given_zt(
                t=torch.full((X.shape[0], 1), 0.5), s=torch.full((X.shape[0], 1), 0.51),
                X_t=X, E_t=E, y_t=y, node_mask=node_mask,
            )
        onthefly.forward = orig_forward
        assert torch.equal(captured["M"], M_or), "sampling: onthefly mask != oracle"

    assert n_nontrivial == n_graphs, "some masks are all-singleton"
    print(f"[c] {dataset}: onthefly == oracle on all {n_graphs} training graphs "
          f"(train path t=1, oracle bank, sampling path)")


def test_c_all():
    check("sbm")
    check("planar")


if __name__ == "__main__":
    test_c_all()
    print("test (c) PASSED")
