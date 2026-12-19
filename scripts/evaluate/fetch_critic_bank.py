"""Generate an independent physical catalog for the prespecified G2 comparison."""

from __future__ import annotations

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

from scripts.evaluate import fetch_learned_bank as previous
from scripts.evaluate import fetch_catalog_replay as physical
from scripts.evaluate import fetch_pairing_grades as catalog


ROOT = catalog.L.ROOT
OUT = ROOT / "build/fetch_critic_20261219"
PROTOCOL = ROOT / "runs/fetch_critic_20261219/protocol.md"
SEAL = "98883f43586138a430cace0aafed402534c98de8473e396f06d30e70ab1547d8"
SEEDS = tuple(range(82800, 82864))
WORKERS = 3


def previous_inputs():
    if catalog.L.sha(PROTOCOL) != SEAL:
        raise ValueError("G2 protocol changed")
    sources, prior, seen = previous.previous_inputs()
    receipt = previous.OUT / "physical_receipt.json"
    bank = previous.OUT / "bank.npz"
    old = json.loads(receipt.read_text())
    if (old["seeds"] != list(previous.SEEDS) or not old["physical_checks_passed"]
            or old["sha256"] != catalog.L.sha(bank)
            or old["replay_source"] != sources["replay_source"]
            or old["protocol"] != catalog.L.sha(previous.PROTOCOL)):
        raise ValueError("Prior 82100 bank differs from its receipt")
    sources["learned_support"] = sources.pop("replay_source")
    sources["replay_source"] = catalog.L.sha(__file__)
    prior["learned"] = dict(first=previous.SEEDS[0], last=previous.SEEDS[-1],
                            receipt_sha256=catalog.L.sha(receipt), bank_sha256=old["sha256"])
    seeds = set(physical.SMOKE)
    for record in prior.values():
        seeds.update(range(record["first"], record["last"] + 1))
    if len(set(SEEDS)) != 64 or not seeds.isdisjoint(SEEDS):
        raise ValueError("G2 seed overlap")
    with np.load(bank, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["seed"], previous.SEEDS)
        for key, values in previous.fingerprints(archive).items():
            seen[key].update(values)
    return sources, prior, seen


def main():
    bank, receipt = OUT / "bank.npz", OUT / "physical_receipt.json"
    if bank.exists() or receipt.exists():
        raise FileExistsError("G2 bank or receipt already exists")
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
    duration = perf_counter() - t
    data = catalog.L.stack(rows)
    checks = physical.validate(data, SEEDS)
    unique = previous.fingerprints(data)
    for key, values in unique.items():
        if len(values) != len(SEEDS) or not seen[key].isdisjoint(values):
            raise ValueError(f"G2 duplicated or overlapping {key}")
    if previous_inputs() != (sources, prior, seen):
        raise RuntimeError("G2 source or inputs changed during generation")

    payload = io.BytesIO()
    np.savez(payload, **data)
    buffer = payload.getbuffer()
    digest = hashlib.sha256(buffer).hexdigest()
    OUT.mkdir(parents=True, exist_ok=True)
    with bank.open("xb") as dst:
        if dst.write(buffer) != buffer.nbytes:
            raise OSError("Incomplete G2 physical bank")
    result = dict(
        split="prospective_critic_evaluation", generator="scripts.evaluate.fetch_pairing_grades.family",
        protocol=SEAL, protocol_name=str(PROTOCOL.relative_to(ROOT)),
        **sources, catalog_protocol=catalog.L.sha(catalog.OUT / "grades.md"), prior_splits=prior,
        prior_smoke_seeds=list(physical.SMOKE), disjoint_seeds=True,
        unique_and_disjoint_inputs={k: len(v) for k, v in unique.items()},
        python=sys.version.split()[0], machine=platform.machine(), numpy=np.__version__,
        mujoco=catalog.M.mj.__version__, gymnasium=catalog.L.gym.__version__,
        gymnasium_robotics=catalog.L.gr.__version__, workers=WORKERS,
        threads={k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")},
        started_utc=started_at, finished_utc=datetime.now(timezone.utc).isoformat(),
        time=perf_counter()-start, generation_seconds=duration, worker_cpu_seconds=sum(cpu),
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
