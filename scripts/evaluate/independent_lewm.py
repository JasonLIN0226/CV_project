"""Paired local-transition preflight using LeWM's original projected target."""
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from scripts.evaluate.independent_lewm_model import load


def estimate(samples, theta):
    lo, hi = np.quantile(samples, [.025, .975])
    return {"mean": float(theta), "lo": float(lo), "hi": float(hi)}


def paired(native, persistence, donor, selected):
    n = len(native)//3
    assert selected.any(1).all() and native.shape == persistence.shape == selected.shape
    assert donor.shape == (n*3, 3, n)

    def aggregate(values):
        weight = selected.astype(np.float64)/selected.sum(1, keepdims=True)
        if values.ndim == 3:
            weight = weight[..., None]
        score = (weight*values).sum(1)
        return score.reshape(n, 3, *score.shape[1:]).mean(1)

    a, b, matrix = map(aggregate, [native, persistence, donor])
    np.testing.assert_allclose(matrix.diagonal(), a, atol=1e-6, rtol=1e-4)
    np.fill_diagonal(matrix, 0)
    indices = np.random.default_rng(13901).integers(n, size=(20000, n))
    counts = np.eye(n)[indices].sum(1)
    observed = a[indices].mean(1)
    baseline = b[indices].mean(1)
    denom = n-counts
    assert np.all(denom > 0)
    sampled = ((counts @ matrix.T) * counts / denom).sum(1)/n
    shuffled = matrix.sum()/(n*(n-1))
    return {"native": estimate(observed, a.mean()), "persistence": estimate(baseline, b.mean()),
            "shuffled": estimate(sampled, shuffled),
            "native_minus_persistence": estimate(observed-baseline, (a-b).mean()),
            "native_minus_shuffled": estimate(observed-sampled, a.mean()-shuffled),
            "families": n, "selected_blocks": int(selected.sum())}


@torch.inference_mode()
def score(model, work, out, version, norm):
    with np.load(work/(version+"_dev.npz"), allow_pickle=False) as f:
        pixels, a = torch.from_numpy(f["rgb"]), torch.from_numpy(f["actions"])
    assert len(pixels) == 96 and pixels.shape[1] == 6 and a.shape == (96, 5, 5, 2)
    start = time.perf_counter()
    z = torch.cat([model.encode(batch) for batch in pixels.flatten(0, 1).split(32)]).reshape(96, 6, 192)
    print("encoded", version, time.perf_counter()-start)
    assert torch.isfinite(z).all()
    mu = a.new_tensor(norm["mean"])
    sd = a.new_tensor(norm["std"])
    actions = ((a-mu)/sd).flatten(2)
    contexts = torch.stack([z[:, i:i+3] for i in range(3)], dim=1)
    chunks = torch.stack([actions[:, i:i+3] for i in range(3)], dim=1)
    y = z[:, 3:6]
    assert torch.equal(pixels[:, 1:4].reshape(32, 3, 3, 96, 96, 3), pixels[::3, None, 1:4].expand(-1, 3, -1, -1, -1, -1))
    assert torch.equal(chunks[::3, None].expand(-1, 3, -1, -1, -1), chunks.reshape(32, 3, 3, 3, 10))
    x = contexts.flatten(0, 1)
    inp = chunks.flatten(0, 1)
    pred = model(x, inp)[:, -1].reshape(96, 3, 192)
    native = (pred-y).square().mean(-1)
    persistence = (contexts[:, :, -1]-y).square().mean(-1)
    replacement = chunks[::3, :, -1]
    donor = []
    for action in replacement:
        changed = chunks.clone()
        changed[:, :, -1] = action
        prediction = model(x, changed.flatten(0, 1))[:, -1].reshape_as(y)
        donor.append((prediction-y).square().mean(-1))
    matrix = torch.stack(donor, dim=-1)
    seconds = time.perf_counter()-start
    assert torch.isfinite(matrix).all() and torch.isfinite(native).all()
    contact = np.load(work/(version+"_contact.npy"), allow_pickle=False)
    ordinary = np.zeros_like(contact)
    ordinary[:, 0] = True
    assert not (ordinary & contact).any()
    regular = paired(native.numpy(), persistence.numpy(), matrix.numpy(), ordinary)
    touched = paired(native.numpy(), persistence.numpy(), matrix.numpy(), contact)
    frame = y[:, 1].reshape(32, 3, -1)
    variance = (frame-frame.mean(1, keepdim=True)).square().mean((1, 2)).numpy()
    draws = np.random.default_rng(13901).integers(32, size=(20000, 32))
    outputs = dict(predictions=pred, contexts=contexts, target=y, observed=native, persistence=persistence,
                   donor=matrix, contact=contact, sibling_variance=variance)
    np.savez_compressed(out/(version+"_outcomes.npz"), **{k: np.asarray(val) for k, val in outputs.items()})
    torch.save({"projected": z, "actions": actions}, work/(version+"_embeddings.pt"))
    return dict(ordinary=regular, contact=touched, seconds=seconds, frames_encoded=576,
                forecast_examples=288, donor_forecast_examples=32*288,
                between_sibling_variance_at_query=estimate(variance[draws].mean(1), variance.mean()),
                query_error=native[:, 1].mean().item(),
                max_abs_zscore=actions.abs().max().item(),
                passes=regular["native_minus_persistence"]["hi"] < 0 and touched["native_minus_shuffled"]["hi"] < 0)


def main():
    work = Path(os.environ["BM_SCRATCH"])/"reproduction/independent_lewm_20261212"
    out = Path(os.environ["BM_REPO"])/"runs/independent_lewm_20261212"
    norm = json.loads((out/"normalization.json").read_text())
    interface = json.loads((out/"interface.json").read_text())
    assert norm["sha256"] == "7cfbd6d90fa2f27876379a5ff169715a36ed82edbda64f9e5b5bfa34d212f318"
    assert max(abs(x) for x in norm["mean"]) < .1 and all(.01 < s < .8 for s in norm["std"])
    assert norm["action_sha256"] == "db62c4b5317b53e1e256140146b512419a79f27f805f411637a18be8bcc18011"
    assert norm["finite_count"] == 2336736
    model = load(work, out)
    report = {"normalizer_job": norm["job"], "check_job": interface["job"],
              "job": os.environ["SLURM_JOB_ID"], "torch": str(torch.__version__), "device": "cpu",
              "sources": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
                          (Path(__file__), Path(__file__).with_name("independent_lewm_model.py"))}}
    for version in ("v5b", "v5c"):
        assert interface[version]["max_pusher_discrepancy"] <= .01
        report[version] = score(model, work, out, version, norm)
        print(version, report[version])
    (out/"development.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
