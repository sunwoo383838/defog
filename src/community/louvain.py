from concurrent.futures import ProcessPoolExecutor

import networkx as nx
import numpy as np
import torch

LOUVAIN_SEED = 0
LOUVAIN_RESOLUTION = 1.0

_POOL = None
_POOL_WORKERS = 0


def louvain_labels(adj, seed=LOUVAIN_SEED, resolution=LOUVAIN_RESOLUTION):
    n = adj.shape[0]
    labels = np.arange(n, dtype=np.int64)
    adj = np.asarray(adj, dtype=bool).copy()
    np.fill_diagonal(adj, False)
    deg = adj.sum(1)
    if n == 0 or deg.sum() == 0:
        return labels
    G = nx.from_numpy_array(adj.astype(np.int8))
    G.remove_nodes_from(np.where(deg == 0)[0].tolist())
    comms = nx.community.louvain_communities(G, resolution=resolution, seed=seed)
    comms = sorted((sorted(c) for c in comms), key=lambda c: c[0])
    next_id = n
    for c in comms:
        labels[c] = next_id
        next_id += 1
    return labels


def labels_to_mask(labels):
    M = (labels[:, None] == labels[None, :])
    np.fill_diagonal(M, True)
    return M


def _one(args):
    adj, seed, resolution = args
    return louvain_labels(adj, seed, resolution)


def set_num_workers(k):
    global _POOL, _POOL_WORKERS
    if _POOL is not None:
        _POOL.shutdown()
        _POOL = None
    _POOL_WORKERS = int(k)
    if _POOL_WORKERS > 0:
        _POOL = ProcessPoolExecutor(max_workers=_POOL_WORKERS)


def batch_labels(adj_batch, n_nodes, seed=LOUVAIN_SEED, resolution=LOUVAIN_RESOLUTION):
    jobs = [(adj_batch[b, :k, :k], seed, resolution) for b, k in enumerate(n_nodes)]
    if _POOL is not None and len(jobs) > 1:
        return list(_POOL.map(_one, jobs))
    return [_one(j) for j in jobs]


def labels_list_to_mask(labels_list, n_max, device):
    bs = len(labels_list)
    M = np.zeros((bs, n_max, n_max), dtype=np.float32)
    for b, lab in enumerate(labels_list):
        k = len(lab)
        M[b, :k, :k] = labels_to_mask(lab)
    idx = np.arange(n_max)
    M[:, idx, idx] = 1.0
    return torch.from_numpy(M).to(device)


def batch_community_mask(E_labels, node_mask, seed=LOUVAIN_SEED, resolution=LOUVAIN_RESOLUTION):
    adj = (E_labels > 0).detach().cpu().numpy()
    n_nodes = node_mask.sum(1).detach().cpu().tolist()
    labels = batch_labels(adj, [int(k) for k in n_nodes], seed, resolution)
    return labels_list_to_mask(labels, E_labels.shape[1], E_labels.device), labels
