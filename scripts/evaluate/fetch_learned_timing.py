"""Single-thread controller timings on the frozen 73100–73163 development inputs."""

import argparse
import ctypes as ct
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import numpy as np
import torch

from scripts.train_scorer import fetch_learned as train
from scripts.aggregate_results.fetch_pairing_order import forecast_many


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "build/fetch_pairing"
DEV = DATA / "rack/pickup.npz"
RUN = ROOT / "runs/fetch_pairing_20261214"
OLD = ROOT / "build/fetch_deploy_cost_20261219/catalog.so"
OLD_C = Path(__file__).with_name("fetch_catalog_kernel.c")
SOURCE = Path(__file__).with_name("fetch_learned_kernel.c")
FLAGS = ["-O3", "-std=c11", "-fno-math-errno", "-ffp-contract=fast", "-shared", "-fPIC"]
NAMES = ["base", *(f"{start}_{arm}" for start in ("warm", "cold") for arm in train.ARMS)]
THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
BLOCKS = 42


def development():
    if train.digest(DEV) != "b729288fc01f184a40b5016e9e62e212f9f61263ae6b556e72cd362b7e792aed":
        raise ValueError("Expected the frozen pickup development panel")
    with np.load(DEV, allow_pickle=False) as d:
        x, center, p, t = d["x"], d["c"], d["p"], d["t"]
        ids, memory, action = d["index"], d["tokens_ref"], d["ref"]
    receipt = json.loads((RUN / "recheck.json").read_text())
    if train.digest(DATA / "recheck.npz") != receipt["sha256"]:
        raise ValueError("Unexpected development sensor file")
    with np.load(DATA / "recheck.npz", allow_pickle=False) as b:
        np.testing.assert_array_equal(b["seed"], np.arange(73100, 73164))
        v = np.stack([b["probe_delta"][..., 0], b["probe_impulse"][..., 0]], axis=-1)
    panel = json.loads((RUN / "pickup_panel.json").read_text())
    z = (np.log(np.maximum(v, .001)) - panel["shift"]) / panel["scale"]
    symbols = np.square(z[..., None, :] - center).sum(-1).argmin(-1)
    index = np.random.default_rng(89571).random((64, 128, 2, 16)).argsort(-1)[..., :8]
    np.testing.assert_array_equal(index, ids)
    codes = np.take_along_axis(symbols[:, None], index, axis=3).reshape(-1, 16)
    np.testing.assert_array_equal(x, codes + 16 * np.arange(16))
    if x.dtype != np.uint8 or t.dtype != np.float64 or t.shape != (17, 17, 1):
        raise ValueError("Unexpected native ABI")
    plan = forecast_many(t, p)
    ranks = np.stack([np.unique(scores, return_inverse=True)[1].reshape(32, 32)
                      for scores in plan]).astype(np.uint16)
    lookup = torch.from_numpy(train.decode(np.arange(256, dtype=np.uint8), center))
    return (np.ascontiguousarray(x), np.ascontiguousarray(t), lookup, np.ascontiguousarray(ranks),
            memory, action.ravel())


def libraries(folder):
    path = Path(folder) / "learned.so"
    subprocess.run(["cc", *FLAGS, str(SOURCE), "-lm", "-o", str(path)], check=True)
    lib = ct.CDLL(str(path))
    lib.learned_bytes.restype = ct.c_size_t
    lib.audit_slots.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_void_p, ct.c_void_p]
    lib.audit_slots.restype = None
    lib.repeat.restype = None
    lib.repeat.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_void_p, ct.c_size_t] + [ct.c_void_p] * 4
    if OLD.is_file():
        dp = OLD
    else:
        dp = Path(folder) / "catalog.so"
        subprocess.run(["cc", "-O3", "-std=c11", "-shared", "-fPIC", str(OLD_C), "-o", str(dp)],
                       check=True)
    return lib, ct.CDLL(str(dp)).catalog, train.digest(dp)


def pack(model, lookup):
    arrays = []
    for layer in [model.net[0], model.net[2], model.net[4]]:
        arrays.extend([layer.weight.detach().numpy().T.ravel(), layer.bias.detach().numpy()])
    arrays.extend([lookup.numpy()[:, 16:].ravel(), torch.arange(16, dtype=torch.float32).log1p().numpy()])
    params = np.concatenate(arrays)
    if params.dtype != np.float32 or not np.isfinite(params).all() or not params.flags.c_contiguous:
        raise ValueError("Invalid network")
    return params


def bind(lib, fn, params, x, table):
    action = np.empty(len(x), np.uint8)
    memory = np.empty((len(x), 2), np.uint8)
    pointers = x.ctypes.data, len(x), params.ctypes.data, table.ctypes.data, action.ctypes.data, memory.ctypes.data
    repeat = lib.repeat

    def run(n):
        repeat(fn, n, *pointers)
        return memory, action
    return run


def mismatch(expected, observed):
    mismatch = np.flatnonzero((expected != observed).reshape(len(expected), -1).any(1))
    return {"count": len(mismatch), "rows": mismatch.tolist()}


def check(lib, x, t, lookup, name, seed):
    report = json.loads((train.OUT / "fits" / f"{name}_{seed}.json").read_text())
    path = train.WORK / "fits" / f"{name}_{seed}.pt"
    if report["weights_sha256"] != train.digest(path) or report["source"] != train.digest(train.__file__):
        raise ValueError(f"Unverified checkpoint {name} {seed}")
    model = train.load_model(name, seed)
    params = pack(model, lookup)
    if params.nbytes != lib.learned_bytes():
        raise ValueError("C policy layout mismatch")
    pool_ids = train.policy.greedy(model, lookup[x.astype(np.int64)], trace=True).numpy()[:, 1:]
    trace = x[np.arange(len(x))[:, None, None], pool_ids]
    reference = train.deploy(model, x, lookup)
    np.testing.assert_array_equal(reference, trace[:, -1])
    commands = train.forecast(reference, t).argmax(1)
    mem, act = bind(lib, lib.learned, params, x, t)(1)
    c_trace = np.empty((len(x), 14, 2), dtype=np.uint8)
    lib.audit_slots(x.ctypes.data, len(x), params.ctypes.data, c_trace.ctypes.data)
    np.testing.assert_array_equal(c_trace[:, -1], mem)
    np.testing.assert_array_equal(act, train.forecast(mem, t).argmax(1))
    return params, dict(weights_sha256=report["weights_sha256"], retained=mismatch(reference, mem),
                        trace=mismatch(trace, c_trace), command=mismatch(commands, act),
                        torch_slots_sha256=sha256(reference.tobytes()).hexdigest(),
                        torch_command_sha256=sha256(commands.astype(np.uint8).tobytes()).hexdigest())


def latency(lib, catalog, ranks, policies, x, t, batch):
    rng = np.random.default_rng(191219 + batch)
    repeats = {"dp": 1024 if batch == 1 else 16, "mlp": 32 if batch == 1 else 1}
    blocks = []
    names = ["dp", *NAMES]
    for block in range(BLOCKS):
        seed = train.SEEDS[block % 3]
        rows = rng.choice(len(x), batch, replace=False)
        stream = x[rows].copy()
        ops = {"dp": bind(lib, catalog, ranks, stream, t)}
        ops.update({k: bind(lib, lib.learned, policies[k, seed], stream, t) for k in NAMES})
        values = {}
        for key in rng.permutation(names).tolist():
            run = ops[key]
            n = repeats["dp" if key == "dp" else "mlp"]
            run(1)
            start = perf_counter_ns()
            run(n)
            values[key] = (perf_counter_ns() - start) / (1000 * n * batch)
        if block >= 3:
            blocks.append(dict(seed=seed, rows=rows.tolist(), microseconds=values))
    samples = np.array([[row["microseconds"][k] for k in names] for row in blocks])
    medians = np.median(samples, axis=0)
    # Block bootstraps keep every policy measured on a common input in the same draw.
    ids = rng.integers(13, size=(10000, 13, 3)) * 3 + np.arange(3)
    med = np.median(samples[ids.reshape(10000, 39)], axis=1)
    ci = np.percentile(med / med[:, :1], [2.5, 97.5], axis=0)
    ratios = {k: [medians[j] / medians[0], *ci[:, j]] for j, k in enumerate(names)}
    return dict(median_us_per_order=dict(zip(names, medians)), method_over_dp=ratios,
                repeats=repeats, random_seed=191219 + batch, blocks=blocks)


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke", action="store_true", help="Check existing fits only, no timings or report")
    args = ap.parse_args()
    if Path.cwd() != ROOT or not all(os.environ.get(k) == "1" for k in THREADS):
        raise ValueError(f"Run from the project root and set {THREADS} to 1")
    train.configure()
    x, t, lookup, ranks, expected, actions = development()
    policies, checks = {}, {}
    with TemporaryDirectory() as tmp:
        lib, catalog, dp_hash = libraries(tmp)
        m, a = bind(lib, catalog, ranks, x, t)(1)
        np.testing.assert_array_equal(m, expected)
        np.testing.assert_array_equal(a, actions)
        for name in NAMES:
            for seed in train.SEEDS:
                key = f"{name}_{seed}"
                if args.smoke and not (train.OUT / "fits" / f"{key}.json").is_file():
                    continue
                policies[name, seed], info = check(lib, x, t, lookup, name, seed)
                checks[key] = info
                print(key, "trace mismatches", info["trace"]["count"],
                      "slot mismatches", info["retained"]["count"],
                      "command mismatches", info["command"]["count"], flush=True)
        if not checks:
            raise RuntimeError("No completed fits found")
        if args.smoke:
            return
        timing = {str(b): latency(lib, catalog, ranks, policies, x, t, b) for b in (1, 128)}
        bytes_used = lib.learned_bytes()
    summary = dict(
        study="Frozen 73100-73163 development inputs only, no outcome data used",
        units="microseconds per order including 16 arrivals and shared 64-command choice",
        scope="Single-thread C, one stream at a time, offline sensor encoding and fitting excluded",
        precision="MLP float32, DP uint16 ranks, common float64 forecast table",
        schedule="42 randomized paired blocks, first 3 dropped, 13 retained per fit seed",
        uncertainty="10000 seed-stratified paired timing block bootstraps, conditional on host and fits",
        platform=platform.platform(), threads={k: os.environ[k] for k in THREADS},
        compiler=subprocess.check_output(["cc", "--version"], text=True).splitlines()[0], flags=FLAGS,
        python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
        sources={str(p.relative_to(ROOT)): train.digest(p) for p in
                 (DEV, OLD_C, SOURCE, Path(__file__).resolve(), Path(train.__file__).resolve())},
        native_dp_sha256=dp_hash, dev_rows=len(x), dp_slots_match=True, dp_actions_match=True,
        static_bytes=dict(dp=ranks.nbytes, mlp_including_token_and_clock_tables=bytes_used,
                          common_decoder=t.nbytes), retained_bytes=2,
        parity=checks, timing=timing)
    with (train.OUT / "timing.json").open("x") as out:
        json.dump(summary, out, indent=2, allow_nan=False)
    for b, block in timing.items():
        print(b, block["median_us_per_order"])


if __name__ == "__main__":
    main()
