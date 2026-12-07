import contextlib

import torch

import models.transformer_model as tm
from src import utils

SUB = 200_000


@torch.no_grad()
def compute_score_stats(model, batches, autocast_dtype=None, repeats=1, seed=12345):
    dev = model.device
    n_layers = len(model.model.tf_layers)
    acc = [dict(samples=[], max=0.0, ent_sum=0.0, ent_n=0, lognv_sum=0.0, entn_sum=0.0, entn_n=0, nonfinite=0) for _ in range(n_layers)]
    cur = {"layer": None, "emask": None}
    hooks = []
    for li, layer in enumerate(model.model.tf_layers):
        def pre(m, args, kwargs, li=li):
            nm = kwargs["node_mask"] if "node_mask" in kwargs else args[3]
            xm = nm.unsqueeze(-1).float()
            cur["layer"], cur["emask"] = li, (xm.unsqueeze(2) * xm.unsqueeze(1)).bool()
        hooks.append(layer.self_attn.register_forward_pre_hook(pre, with_kwargs=True))

    orig_softmax = tm.masked_softmax
    gen = torch.Generator(device="cpu")

    def spy(x, mask, **kw):
        out = orig_softmax(x, mask, **kw)
        a = acc[cur["layer"]]
        em = cur["emask"]
        v = x.float()[em.squeeze(-1)]
        fin = torch.isfinite(v)
        a["nonfinite"] += int((~fin).sum())
        av = v.abs()[fin]
        if av.numel():
            a["max"] = max(a["max"], float(av.max()))
            k = min(SUB, av.numel())
            idx = torch.randint(0, av.numel(), (k,), generator=gen).to(av.device)
            a["samples"].append(av[idx].cpu())
        p = out.float()
        ent = -(p * torch.log(p.clamp_min(1e-30))).sum(dim=2)
        qm = em.any(dim=2).squeeze(-1)
        e = ent[qm]
        e = e[torch.isfinite(e)]
        a["ent_sum"] += float(e.sum())
        a["ent_n"] += e.numel()
        nv = em.squeeze(-1).sum(dim=2).float()[qm]
        a["lognv_sum"] += float(torch.log(nv).sum()) * (e.numel() / max(1, nv.numel()))
        en = ent[qm] / torch.log(nv).view(-1, *([1] * (ent.dim() - 2)))
        en = en[(nv > 1).view(-1, *([1] * (ent.dim() - 2))).expand_as(en) & torch.isfinite(en)]
        a["entn_sum"] += float(en.sum())
        a["entn_n"] += en.numel()
        return out

    was_training = model.training
    model.eval()
    tm.masked_softmax = spy
    losses = []
    try:
        with torch.random.fork_rng(devices=[dev] if dev.type == "cuda" else []):
            gen.manual_seed(seed)
            for r in range(repeats):
                for bi, b in enumerate(batches):
                    b = b.to(dev)
                    d, nm = utils.to_dense(b.x, b.edge_index, b.edge_attr, b.batch)
                    d = d.mask(nm)
                    torch.manual_seed(seed + 1000 * r + bi)
                    noisy = model.apply_noise(d.X, d.E, b.y, nm)
                    if model.community != "none":
                        src_E = d.E if model.community == "oracle" else noisy["E_t"]
                        noisy["comm_mask"] = model.community_mask_from_E(src_E, nm)
                    ctx = (torch.autocast(dev.type, dtype=autocast_dtype) if autocast_dtype is not None
                           else contextlib.nullcontext())
                    with ctx:
                        extra = model.compute_extra_data(noisy)
                        pred = model.forward(noisy, extra, nm)
                        loss = model.train_loss(masked_pred_X=pred.X, masked_pred_E=pred.E, pred_y=pred.y,
                                                true_X=d.X, true_E=d.E, true_y=b.y, log=False)
                    losses.append(float(loss))
    finally:
        tm.masked_softmax = orig_softmax
        for h in hooks:
            h.remove()
        model.train(was_training)

    layers = []
    for li, a in enumerate(acc):
        s = torch.cat(a["samples"]) if a["samples"] else torch.zeros(1)
        layers.append(dict(layer=li, abs_median=float(s.median()), abs_p99=float(torch.quantile(s[:16_000_000], 0.99)),
                           abs_max=a["max"], attn_entropy_mean=a["ent_sum"] / max(1, a["ent_n"]),
                           log_n_valid_mean=a["lognv_sum"] / max(1, a["ent_n"]),
                           attn_entropy_norm_mean=a["entn_sum"] / max(1, a["entn_n"]), nonfinite=a["nonfinite"]))
    return dict(loss_mean=sum(losses) / len(losses), n_forward=len(losses), losses=losses, layers=layers)


def precision_to_dtype(precision):
    p = str(precision)
    return torch.bfloat16 if p.startswith("bf16") else torch.float16 if p.startswith("16") else None
