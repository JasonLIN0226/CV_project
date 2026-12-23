"""Create an untouched physical evaluation bank for the learned Fetch comparison."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import platform
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from time import perf_counter

import numpy as np

from scripts.evaluate import fetch_catalog_replay as physical
from scripts.evaluate import fetch_pairing_grades as catalog


ROOT = catalog.L.ROOT
OUT = ROOT / "build/fetch_learned_20261219"
PROTOCOL = ROOT / "runs/fetch_learned_20261219/protocol.md"
SEEDS = tuple(range(82100, 82164))
WORKERS = 2


def fingerprints(data):
    return {key: {hashlib.sha256(row.tobytes()).hexdigest() for row in data[key]}
            for key in ("state", "profiles")}


def previous_inputs():
    sources, prior = physical.check_sources()
    sources.update(replay_support=catalog.L.sha(physical.__file__), replay_source=catalog.L.sha(__file__))
    deployment = physical.OUT / "physical_receipt.json"
    old = json.loads(deployment.read_text())
    if old["replay_source"] != sources["replay_support"] or old["seeds"] != list(physical.SEEDS):
        raise ValueError("Earlier replay definition differs from its receipt")
    prior["deploy_cost"] = dict(first=physical.SEEDS[0], last=physical.SEEDS[-1],
                                receipt_sha256=catalog.L.sha(deployment))
    seen_seeds = set(physical.SMOKE)
    seen_inputs = {"state": set(), "profiles": set()}
    for split, record in prior.items():
        path = physical.OUT / "bank.npz" if split == "deploy_cost" else catalog.WORK / f"{split}.npz"
        receipt = deployment if split == "deploy_cost" else catalog.OUT / f"{split}.json"
        digest = catalog.L.sha(path)
        if digest != json.loads(receipt.read_text())["sha256"]:
            raise ValueError(f"Earlier physical bank differs from its receipt: {split}")
        record["bank_sha256"] = digest
        with np.load(path, allow_pickle=False) as data:
            expected = range(record["first"], record["last"] + 1)
            np.testing.assert_array_equal(data["seed"], list(expected))
            seen_seeds.update(expected)
            for key, values in fingerprints(data).items():
                seen_inputs[key].update(values)
    if len(set(SEEDS)) != 64 or not seen_seeds.isdisjoint(SEEDS):
        raise ValueError("The evaluation seeds must be distinct and disjoint from every previous split")
    return sources, prior, seen_inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol-sha256", required=True)
    args = parser.parse_args()
    if not PROTOCOL.stat().st_size or catalog.L.sha(PROTOCOL) != args.protocol_sha256:
        raise ValueError("Protocol does not match its pre-generation seal")
    bank, receipt = OUT / "bank.npz", OUT / "physical_receipt.json"
    if bank.exists() or receipt.exists():
        raise FileExistsError("Refusing to replace a physical bank or receipt")
    start = perf_counter()
    started_at = datetime.now(timezone.utc).isoformat()
    sources, prior, seen = previous_inputs()
    rows, cpu = [], []
    t = perf_counter()
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for row, seconds in pool.map(physical.generate_one, SEEDS):
            rows.append(row)
            cpu.append(seconds)
            if len(rows) % 8 == 0:
                print(f"Generated {len(rows)}/{len(SEEDS)} in {perf_counter()-t:.1f}s", flush=True)
    generation_seconds = perf_counter() - t
    data = catalog.L.stack(rows)
    checks = physical.validate(data, SEEDS)
    unique = fingerprints(data)
    for key, values in unique.items():
        if len(values) != len(SEEDS) or not seen[key].isdisjoint(values):
            raise ValueError(f"Duplicate or overlapping physical fixture {key}")
    if catalog.L.sha(PROTOCOL) != args.protocol_sha256 or previous_inputs() != (sources, prior, seen):
        raise RuntimeError("Inputs changed during generation")

    # Seal the bytes in memory. Leave the on-disk bank unopened for the independent evaluation.
    payload = io.BytesIO()
    np.savez(payload, **data)
    buffer = payload.getbuffer()
    digest = hashlib.sha256(buffer).hexdigest()
    OUT.mkdir(parents=True, exist_ok=True)
    with bank.open("xb") as dst:
        if dst.write(buffer) != buffer.nbytes:
            raise OSError("Incomplete physical bank write")
    result = dict(
        split="prospective_learned_evaluation", generator="scripts.evaluate.fetch_pairing_grades.family",
        protocol=args.protocol_sha256, protocol_name=str(PROTOCOL.relative_to(ROOT)),
        **sources, catalog_protocol=catalog.L.sha(catalog.OUT / "grades.md"), prior_splits=prior,
        prior_smoke_seeds=list(physical.SMOKE), disjoint_seeds=True,
        unique_and_disjoint_inputs={k: len(v) for k, v in unique.items()},
        python=sys.version.split()[0], machine=platform.machine(), numpy=np.__version__,
        mujoco=catalog.M.mj.__version__, gymnasium=catalog.L.gym.__version__,
        gymnasium_robotics=catalog.L.gr.__version__, workers=WORKERS,
        threads={k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")},
        started_utc=started_at, finished_utc=datetime.now(timezone.utc).isoformat(),
        time=perf_counter() - start, generation_seconds=generation_seconds, worker_cpu_seconds=sum(cpu),
        seeds=list(SEEDS), n=len(SEEDS), shots_per_fixture=256, joint_shots=256*len(SEEDS),
        repeats=2*len(SEEDS), probes=32*len(SEEDS), exclusions=0, **checks,
        sha256=digest, bank_bytes=buffer.nbytes, digest_scope="serialized bytes before exclusive write",
    )
    with receipt.open("x") as dst:
        json.dump(result, dst, indent=2, allow_nan=False)
        dst.write("\n")
    print(json.dumps({k: result[k] for k in ("n", "time", "sha256", "protocol", "physical_checks_passed")}))
    return 0 if checks["physical_checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
