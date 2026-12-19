"""Replay the unchanged two-puck catalog in a fresh, fixed development bank."""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from scripts.evaluate import fetch_pairing_grades as catalog


ROOT = catalog.L.ROOT
OUT = ROOT / "build/fetch_deploy_cost_20261219"
SEEDS = tuple(range(81500, 81564))
SMOKE = (81490,)
WORKERS = 3
SHAPES = {
    "seed": (), "profiles": (2, 16, 2), "history": (4, 9), "state": (323,),
    "probe": (2, 16, 26, 18), "probe_start": (2, 4, 9), "probe_impulse": (2, 16, 3),
    "probe_delta": (2, 16, 3), "probe_exit": (2, 16), "trace": (16, 16, 26, 18),
    "contact": (16, 16, 3), "effort": (16, 16), "violation": (16, 16), "delta": (16, 16, 3),
}


def check_sources():
    modules = dict(source=catalog, calibration=catalog.B, base=catalog.M, launcher=catalog.L)
    prior = json.loads((catalog.OUT / "recheck.json").read_text())
    digests = {key: catalog.L.sha(mod.__file__) for key, mod in modules.items()}
    if any(prior[k] != value for k, value in digests.items()):
        raise ValueError("Catalog sources differ from the prior physical receipt")
    if catalog.M.mj.__version__ != prior["mujoco"]:
        raise ValueError("MuJoCo version differs from the prior physical receipt")
    old = {}
    for split, values in {**catalog.B.SPLITS, **catalog.SPLITS}.items():
        receipt = catalog.OUT / f"{split}.json"
        if json.loads(receipt.read_text())["seeds"] != list(values):
            raise ValueError(f"Seed mismatch in prior split {split}")
        if set(values).intersection(SEEDS + SMOKE):
            raise ValueError(f"Seed overlap with {split}")
        old[split] = dict(first=values[0], last=values[-1], receipt_sha256=catalog.L.sha(receipt))
    return digests, old


def generate_one(seed):
    start = process_time()
    row = catalog.family(seed)
    return row, process_time() - start


def validate(data, seeds):
    if set(data) != set(SHAPES):
        raise ValueError("Unexpected bank fields")
    for key, shape in SHAPES.items():
        if data[key].shape != (len(seeds), *shape) or not np.isfinite(data[key]).all():
            raise ValueError(f"Malformed physical records for {key}")
    np.testing.assert_array_equal(data["seed"], seeds)
    deviation = np.abs(data["profiles"] / catalog.STOCK - 1)
    if deviation.max() > .03 + 1e-12:
        raise ValueError("Profile outside the fixed manufacturing tolerance")
    np.testing.assert_array_equal(data["delta"], data["trace"][:, :, :, -1, 6:9]
                                  - data["history"][:, None, None, -1, 6:9])
    for k in range(2):
        xyz = slice(3 + 3*k, 6 + 3*k)
        np.testing.assert_array_equal(data["probe_delta"][:, k], data["probe"][:, k, :, -1, xyz]
                                      - data["probe_start"][:, k, None, -1, xyz])
    np.testing.assert_array_equal(data["effort"], (data["trace"][..., -1]**2).sum(-1))
    for name, speed in (("trace", .85), ("probe", .65)):
        expected = np.where(np.arange(1, 27)*speed <= 4.45 + 1e-12, speed, 0.)
        if not np.all(data[name][..., -1] == expected):
            raise ValueError(f"Command mismatch in {name}")
    contacts = data["contact"]
    mismatch = (contacts != [True, False, True]).any(-1)
    return dict(
        finite=True, exact_initial_states_and_two_joint_replays_per_fixture=True,
        largest_relative_material_deviation=float(deviation.max()),
        contact_order=["puck_to_puck", "robot_to_far_puck", "robot_to_near_puck"],
        contacts=contacts.mean((0, 1, 2)).tolist(), contact_mismatches=int(mismatch.sum()),
        exits=int(data["violation"].sum()), calibration_exits=int(data["probe_exit"].sum()),
        physical_checks_passed=not (mismatch.any() or data["violation"].any() or data["probe_exit"].any()),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true", help="Run only 81490, save no files")
    mode.add_argument("--protocol", type=Path, help="Path to the locked development protocol for the 64 fixtures")
    args = parser.parse_args()
    start = perf_counter()
    started_at = datetime.now(timezone.utc).isoformat()
    seeds = SMOKE if args.smoke else SEEDS
    workers = 1 if args.smoke else WORKERS
    digests, prior_seeds = check_sources()
    code_sha = catalog.L.sha(__file__)
    bank, receipt = OUT / "bank.npz", OUT / "physical_receipt.json"
    if not args.smoke:
        protocol = args.protocol.resolve()
        protocol_sha = catalog.L.sha(protocol)
        if not protocol.stat().st_size:
            raise ValueError("Empty protocol")
        OUT.mkdir(parents=True, exist_ok=True)
        if bank.exists() or receipt.exists():
            raise FileExistsError("A physical bank or receipt already exists")
    before_generation = perf_counter()
    rows, costs = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for row, seconds in pool.map(generate_one, seeds):
            rows.append(row)
            costs.append(seconds)
            if len(rows) % 8 == 0:
                print(f"Generated {len(rows)}/{len(seeds)} in {perf_counter() - before_generation:.1f}s", flush=True)
    generation_seconds = perf_counter() - before_generation
    data = catalog.L.stack(rows)
    checks = validate(data, seeds)
    result = dict(
        split="smoke" if args.smoke else "prospective_development",
        generator="scripts.evaluate.fetch_pairing_grades.family", prior_splits=prior_seeds,
        **digests, replay_source=code_sha, catalog_protocol=catalog.L.sha(catalog.OUT / "grades.md"),
        python=sys.version.split()[0], machine=platform.machine(), numpy=np.__version__,
        mujoco=catalog.M.mj.__version__, gymnasium=catalog.L.gym.__version__,
        gymnasium_robotics=catalog.L.gr.__version__, workers=workers,
        threads={k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")},
        started_utc=started_at, generation_seconds=generation_seconds, worker_cpu_seconds=sum(costs),
        seeds=list(seeds), n=len(seeds), shots_per_fixture=256, joint_shots=256*len(seeds),
        repeats=2*len(seeds), probes=32*len(seeds), exclusions=0, **checks,
    )
    if not args.smoke:
        if (catalog.L.sha(protocol) != protocol_sha or catalog.L.sha(__file__) != code_sha
                or check_sources() != (digests, prior_seeds)):
            raise RuntimeError("Protocol or source changed during physical generation")
        with bank.open("xb") as dst:
            np.savez(dst, **data)
        with np.load(bank, allow_pickle=False) as stored:
            for key in SHAPES:
                np.testing.assert_array_equal(stored[key], data[key])
        result.update(protocol=protocol_sha, protocol_name=protocol.name, sha256=catalog.L.sha(bank),
                      bank_bytes=bank.stat().st_size, verified_serialization=True)
    result.update(time=perf_counter() - start, finished_utc=datetime.now(timezone.utc).isoformat())
    if not args.smoke:
        with receipt.open("x") as dst:
            json.dump(result, dst, indent=2, allow_nan=False)
            dst.write("\n")
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if checks["physical_checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
