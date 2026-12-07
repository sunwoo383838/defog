import os
import subprocess
import sys
import tempfile

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable
BASE_COMMIT = os.environ.get("DEFOG_BASE", "upstream")


def _export_old(tmp):
    old = os.path.join(tmp, "old")
    os.makedirs(old)
    subprocess.run(
        f"git -C {ROOT} archive {BASE_COMMIT} | tar -x -C {old}", shell=True, check=True
    )
    os.symlink(os.path.join(ROOT, "data"), os.path.join(old, "data"))
    return old


def _dump(root, dataset, out):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", CUBLAS_WORKSPACE_CONFIG=":4096:8")
    r = subprocess.run(
        [PY, os.path.join(ROOT, "tests", "_dump_forward.py"), root, dataset, out],
        cwd=tempfile.mkdtemp(), env=env, capture_output=True, text=True,
    )
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return torch.load(out, weights_only=False)


def _same(a, b, path=""):
    if isinstance(a, dict):
        assert a.keys() == b.keys(), f"{path}: keys differ {set(a) ^ set(b)}"
        for k in a:
            _same(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), f"{path}: len {len(a)} vs {len(b)}"
        for i, (x, y) in enumerate(zip(a, b)):
            _same(x, y, f"{path}[{i}]")
    else:
        assert torch.equal(a, b), f"{path}: max|diff|={(a.float() - b.float()).abs().max()}"


def check(dataset):
    with tempfile.TemporaryDirectory() as tmp:
        old = _export_old(tmp)
        r_old = _dump(old, dataset, os.path.join(tmp, "old.pt"))
        r_new = _dump(ROOT, dataset, os.path.join(tmp, "new.pt"))
    _same(r_old, r_new, dataset)
    print(f"[a] {dataset}: identical ({len(r_new['init'])} tensors in state_dict, "
          f"loss b0={r_new['b0_loss'].item():.6f}, {len(r_new['samples'])} samples)")


def test_a_sbm():
    check("sbm")


def test_a_planar():
    check("planar")


if __name__ == "__main__":
    test_a_sbm()
    test_a_planar()
    print("test (a) PASSED")
