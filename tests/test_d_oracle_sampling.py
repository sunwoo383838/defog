import os
import pickle
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _build import build, dense, first_batches

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def check_mask_for_sizes(model):
    from community.louvain import labels_to_mask

    model._build_oracle_bank()
    sizes = np.array(sorted(model._oracle_bank.keys()))
    missing = [s for s in range(sizes.min(), sizes.max()) if s not in model._oracle_bank]
    req = [int(sizes[0]), int(sizes[len(sizes) // 2]), int(sizes.min()) - 3, int(sizes.max()) + 4]
    if missing:
        req.append(int(missing[0]))
    n_nodes = torch.tensor(req)
    n_max = int(n_nodes.max())
    model._oracle_match = []
    M = model.oracle_mask_for_sizes(n_nodes, n_max)
    assert M.shape == (len(req), n_max, n_max)
    for b, k in enumerate(req):
        lab = np.asarray(model._oracle_batch_labels[b])
        kk, m = model._oracle_match[b]
        assert kk == k and len(lab) == k
        assert abs(m - k) == np.abs(sizes - k).min(), "not the closest bank size"
        if k in model._oracle_bank:
            assert m == k, "exact size available but not used"
        r = min(k, m)
        assert any(np.array_equal(lab[:r], c[:r]) for c in model._oracle_bank[m]), "not a bank prefix"
        if m < k:
            pad = lab[m:]
            assert len(set(pad.tolist())) == k - m and not set(pad.tolist()) & set(lab[:m].tolist())
        Mb = M[b].cpu().numpy()
        assert np.array_equal(Mb[:k, :k], labels_to_mask(lab).astype(np.float32))
        off = Mb.copy()
        off[:k, :k] = 0
        np.fill_diagonal(off, 0)
        assert off.sum() == 0, "padded rows/cols not zero"
        assert np.all(np.diag(Mb) == 1)
    return req


def check_sample_batch(model, req):
    from community.louvain import labels_list_to_mask

    seen = []
    orig = model.forward

    def spy(noisy_data, extra_data, nm):
        seen.append((noisy_data["comm_mask"].clone(), nm.clone(), noisy_data["E_t"].clone()))
        return orig(noisy_data, extra_data, nm)

    model.forward = spy
    model._dump = []
    model.dump_partitions = True
    n_nodes = torch.tensor(req)
    cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as d:
        os.chdir(d)
        try:
            with torch.no_grad():
                model.sample_batch(batch_id=0, batch_size=len(req), keep_chain=0,
                                   number_chain_steps=model.cfg.sample.sample_steps,
                                   save_final=0, num_nodes=n_nodes, save_visualization=False)
            recs = pickle.load(open("sample_partitions.pkl", "rb"))
        finally:
            os.chdir(cwd)
            model.forward = orig
            model.dump_partitions = False
    assert len(seen) == model.cfg.sample.sample_steps
    M0 = model._oracle_batch_mask
    expect = labels_list_to_mask(model._oracle_batch_labels, int(n_nodes.max()), M0.device)
    assert torch.equal(M0, expect)
    for M, nm, _ in seen:
        assert torch.equal(M, M0), "oracle mask changed during sampling"
        assert torch.equal(nm, torch.arange(nm.shape[1])[None] < n_nodes[:, None]), "node order"
    assert len(recs) == len(req)
    for b, r in enumerate(recs):
        assert r["adj"].shape == (req[b], req[b])
        assert np.array_equal(r["given_labels"], model._oracle_batch_labels[b])
    return seen


def check_override(model, sample_mode, batch):
    from community.louvain import batch_community_mask

    model.sample_community = sample_mode
    X, E, y, node_mask = dense(batch)
    captured = {}
    orig = model.forward

    def spy(noisy_data, extra_data, nm):
        captured["M"] = noisy_data["comm_mask"]
        captured["out"] = orig(noisy_data, extra_data, nm)
        return captured["out"]

    model.forward = spy
    torch.manual_seed(0)
    noisy = model.apply_noise(X, E, y, node_mask, t=torch.full((X.shape[0], 1), 0.5))
    with torch.no_grad():
        model.sample_p_zs_given_zt(t=torch.full((X.shape[0], 1), 0.5),
                                   s=torch.full((X.shape[0], 1), 0.51),
                                   X_t=noisy["X_t"], E_t=noisy["E_t"], y_t=noisy["y_t"],
                                   node_mask=node_mask)
    model.forward = orig
    M = captured["M"]
    if sample_mode == "onthefly":
        E_lab = noisy["E_t"][..., : model.dataset_info.output_dims["E"]].argmax(-1)
        E_lab = E_lab * (node_mask.unsqueeze(1) & node_mask.unsqueeze(2))
        ref, _ = batch_community_mask(E_lab, node_mask, model.louvain_seed, model.louvain_resolution)
        assert torch.equal(M, ref)
    else:
        assert torch.all(M == 1)
        with torch.no_grad():
            extra = model.compute_extra_data({**noisy, "comm_mask": M})
            mods = [m for m in model.model.modules() if hasattr(m, "b_same")]
            for m in mods:
                m.b_same.fill_(0.7)
                m.b_diff.fill_(-0.3)
            out1 = model.forward({**noisy, "comm_mask": M}, extra, node_mask)
            saved = [(m.b_same.clone(), m.b_diff.clone()) for m in mods]
            for m in mods:
                m.b_same.zero_()
                m.b_diff.zero_()
            out0 = model.forward({**noisy, "comm_mask": M}, extra, node_mask)
            for m, (a, b) in zip(mods, saved):
                m.b_same.copy_(a)
                m.b_diff.copy_(b)
        for a, b in ((out1.X, out0.X), (out1.E, out0.E)):
            assert torch.allclose(a, b, atol=1e-5), (a - b).abs().max()


def test_d():
    _, dm, model = build(ROOT, "sbm", ["model.community=oracle", "sample.sample_steps=2"])
    model.eval()
    req = check_mask_for_sizes(model)
    check_sample_batch(model, req)
    batch = first_batches(dm, 1)[0]
    check_override(model, "onthefly", batch)
    check_override(model, "none", batch)
    model.sample_community = "oracle"
    print(f"[d] sbm: oracle sampling path ok for sizes {req} "
          f"(bank sizes {min(model._oracle_bank)}-{max(model._oracle_bank)}); "
          f"override onthefly / none ok")


if __name__ == "__main__":
    test_d()
    print("test (d) PASSED")
