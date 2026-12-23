"""Paired native timing of all frozen pickup policies on 73100–73163 only."""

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

from scripts.evaluate import fetch_catalog_cost as catalog
from scripts.evaluate import fetch_learned_timing as native
from scripts.train_scorer import fetch_critic as critic
from scripts.train_scorer import fetch_learned as mlp


REFERENCE = "future_regret"
SEEDS = mlp.SEEDS


def table_policies(x, t):
    dev_path = critic.OUT / "dev.json"
    lock = json.loads((critic.OUT / "lock.json").read_text())
    audit = json.loads(dev_path.read_text())
    weights = critic.WORK / "critics.npz"
    if (lock["reference"] != REFERENCE or lock["dev"] != mlp.digest(dev_path)
            or audit["weights"] != mlp.digest(weights) or audit["source"] != mlp.digest(critic.__file__)):
        raise ValueError("Unverified fitted policies")
    with np.load(weights, allow_pickle=False) as saved:
        if sorted(set(saved.files) - {"counts"}) != lock["methods"]:
            raise ValueError("Changed table panel")
        for name in lock["methods"]:
            costs = saved[name]
            yield name, -costs, critic.deploy(x, costs)
    with np.load(native.DEV, allow_pickle=False) as archive:
        for name, plan in catalog.rules(t, archive["p"]):
            yield name, np.stack(plan), catalog.gate.retain(x, plan)


def ranked(plan):
    if plan.shape != (14, 32, 32) or not np.isfinite(plan).all():
        raise ValueError("Invalid policy values")
    ranks = np.empty(plan.shape, dtype=np.uint16)
    for step, values in enumerate(plan):
        levels = np.unique(values)
        ranks[step] = np.searchsorted(levels, values)
        np.testing.assert_array_equal(levels[ranks[step]], values)
    return ranks


def verify(lib, kernel, x, table, lookup, dp_ranks, dp_memory, dp_action):
    tables, networks, parity = {}, {}, {}
    for name, scores, reference in table_policies(x, table):
        ranks = ranked(scores)
        tables[name] = ranks
        memory, command = native.bind(lib, kernel, ranks, x, table)(1)
        expected = mlp.forecast(reference, table).argmax(1)
        np.testing.assert_array_equal(reference, memory)
        np.testing.assert_array_equal(expected, command)
        if name == "dp":
            np.testing.assert_array_equal(ranks, dp_ranks)
            np.testing.assert_array_equal(memory, dp_memory)
            np.testing.assert_array_equal(command, dp_action)
        parity[name] = dict(slots_sha256=sha256(memory.tobytes()).hexdigest(),
                            commands_sha256=sha256(command.tobytes()).hexdigest(),
                            ranks_sha256=sha256(ranks.tobytes()).hexdigest(), mismatches=0)
    for name in native.NAMES:
        for seed in SEEDS:
            key = f"{name}_{seed}"
            params, detail = native.check(lib, x, table, lookup, name, seed)
            if any(detail[k]["count"] for k in ("command", "retained", "trace")):
                raise ValueError(f"Numerical mismatch in {key}: {detail}")
            networks[name, seed] = params
            parity[key] = detail
    return tables, networks, parity


def timing(lib, kernel, tables, networks, x, t, batch):
    """The streaming condition walks every development order once per seed."""
    seed = 191221 + batch
    rng = np.random.default_rng(seed)
    names = [REFERENCE, *sorted(set(tables) - {REFERENCE}), *native.NAMES]
    repeats = {1: (1024, 32), 128: (16, 1), 512: (1, 1)}[batch]
    rounds = 13 if batch != 512 else len(x) // batch
    permutations = {s: rng.permutation(len(x)) for s in SEEDS}
    blocks = []
    for cycle in range(-1, rounds):
        for fit in rng.permutation(SEEDS).tolist():
            if batch == 512 and cycle >= 0:
                rows = permutations[fit][cycle*batch:(cycle+1)*batch]
            else:
                rows = rng.choice(len(x), batch, replace=False)
            data = x[rows].copy()
            runs = {name: native.bind(lib, kernel, table, data, t) for name, table in tables.items()}
            runs.update({name: native.bind(lib, lib.learned, networks[name, fit], data, t)
                         for name in native.NAMES})
            values = {}
            for name in rng.permutation(names).tolist():
                op = runs[name]
                count = repeats[0 if name in tables else 1]
                if batch != 512:
                    op(1)
                start = perf_counter_ns()
                op(count)
                values[name] = (perf_counter_ns() - start) / (1000. * count * batch)
            if cycle >= 0:
                blocks.append(dict(seed=fit, rows=rows.tolist(), us=values))
    measured = np.array([[b["us"][k] for k in names] for b in blocks])
    if not np.isfinite(measured).all() or measured.min() <= 0:
        raise ValueError("Invalid timing sample")
    selected = []
    for fit in SEEDS:
        ix = np.array([i for i, b in enumerate(blocks) if b["seed"] == fit])
        if batch == 512:
            seen = np.concatenate([blocks[i]["rows"] for i in ix])
            np.testing.assert_array_equal(np.sort(seen), np.arange(len(x)))
        selected.append(rng.choice(ix, (10000, len(ix)), replace=True))
    draws = np.column_stack(selected)
    point = np.median(measured, axis=0)
    reference = np.median(measured[draws, 0], axis=1)
    ratios = {}
    for i, name in enumerate(names):
        boot = np.median(measured[draws, i], axis=1) / reference
        ratios[name] = [point[i] / point[0], *np.percentile(boot, [2.5, 97.5])]
    by_seed = {s: dict(zip(names, np.median(measured[[b["seed"] == s for b in blocks]], axis=0))) for s in SEEDS}
    return dict(median_us_per_order=dict(zip(names, point)), method_over_future_regret=ratios,
                per_seed_median_us=by_seed, repeats=dict(table=repeats[0], mlp=repeats[1]),
                schedule_seed=seed, blocks=blocks)


@torch.inference_mode()
def main():
    if Path.cwd() != native.ROOT or not all(os.environ.get(k) == "1" for k in native.THREADS):
        raise ValueError(f"Run from the project root and set {native.THREADS} to 1")
    mlp.configure()
    out = critic.OUT / "timing.json"
    if out.exists():
        raise FileExistsError(out)
    x, table, lookup, ranks, mem, actions = native.development()
    with TemporaryDirectory() as tmp:
        lib, kernel, so_hash = native.libraries(tmp)
        tables, networks, parity = verify(lib, kernel, x, table, lookup, ranks, mem, actions)
        print("Verified native outputs on", len(x), "development inventories for",
              len(tables), "tables and", len(networks), "neural checkpoints.", flush=True)
        timings = {}
        for batch in (1, 128, 512):
            result = timing(lib, kernel, tables, networks, x, table, batch)
            timings[str(batch)] = result
            print(batch, {k: round(result["median_us_per_order"][k], 5) for k in
                          (REFERENCE, "fixed_regret", "dp", "peak", "coverage",
                           "warm_imitation", "warm_exact_regret", "warm_sample4")}, flush=True)
        net_bytes = lib.learned_bytes()
    files = [Path(__file__), Path(native.__file__), Path(catalog.__file__), Path(critic.__file__),
             native.OLD_C, native.SOURCE, native.DEV, critic.WORK / "critics.npz",
             critic.OUT / "dev.json", critic.OUT / "lock.json"]
    report = dict(
        reference=REFERENCE, dev_seeds=[73100, 73163], dev_rows=len(x),
        scope="Single-thread C controller and common 64-command choice only. Excludes fitting, sensors, simulator.",
        units="microseconds per inventory, 16 arrivals processed serially",
        parity=parity, native_dp_sha256=so_hash,
        static_bytes=dict(each_table=ranks.nbytes, mlp_including_token_and_clock_tables=net_bytes,
                          common_decoder=table.nbytes), retained_bytes=2,
        implementation="All tables use catalog.so, rank exact ties equally and select first maximum. "
                       "MLPs use float32 C with the same float64 forecast table.",
        design="One unscored warm-up block per seed and batch size. Randomized seed and method order. "
               "Batches 1 and 128 warm on each measured input before repeated calls. "
               "Batch 512 uses all development rows in one permutation per fit seed, with no repeats "
               "or per-input warmup. No forced cache eviction.",
        intervals="10000 seed-stratified paired timing block percentile resamples of median ratios. "
                  "Conditional on these fitted policies and this machine.",
        timing=timings, sources={str(f.resolve().relative_to(native.ROOT)): mlp.digest(f) for f in files},
        platform=platform.platform(), threads={k: os.environ[k] for k in native.THREADS},
        compiler=subprocess.check_output(["cc", "--version"], text=True).splitlines()[0],
        mlp_flags=native.FLAGS, torch=torch.__version__, numpy=np.__version__)
    with out.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
