"""Replay both M1 pickup arms on one frozen native setup-only preflight.

Pass the normal fixed-seed pickup arguments, a separate --out and --manifest.
Only the seed schedule changes. The original missing-grasp expert diagnostic,
unconditional propagation of setup failures and policy execution are preserved.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

from scripts.evaluate import native_rmbench_fifo as fifo
from scripts.evaluate import native_rmbench_pickup as pickup
from scripts.evaluate import native_rmbench_resume as resume
from scripts.evaluate import native_rmbench_trace as trace


HERE = Path(__file__).resolve()
SCAN = HERE.with_name("native_rmbench_stability.py")
TASK = pickup.TASK
MANIFEST = "RM_STABLE_PICKUP_MANIFEST"
FAILED_SEED = 100058


def _sources():
    return {p.name: resume._sha(p.read_bytes()) for p in (HERE, pickup.HERE, SCAN)}


def binding(manifest_path, released_seeds):
    """Validate the two independent scans against the original seed order."""
    from scripts.evaluate.native_rmbench_stability import read_manifest

    path = Path(manifest_path)
    before = resume._sha(path.read_bytes())
    published = list(released_seeds)
    manifest = read_manifest(path, published)
    excluded, reserve = manifest["excluded"], manifest["reserve"]
    seeds = manifest["seeds"]
    sources = _sources()
    if (manifest["task"] != TASK or manifest["source"] != fifo.SOURCE
            or manifest["method"] != sources[SCAN.name] or resume._sha(path.read_bytes()) != before
            or manifest["published_seeds"] != published or len(published) != resume.N
            or FAILED_SEED not in excluded or FAILED_SEED not in published
            or len(set(excluded)) != len(excluded) or set(excluded).intersection(seeds)
            or len(reserve) != len(set(excluded).intersection(published))
            or any(s <= published[-1] for s in reserve)
            or seeds != [s for s in published if s not in excluded] + reserve
            or len(seeds) != resume.N or seeds != sorted(set(seeds))
            or any(type(s) is not int for s in seeds)
            or [e["seed"] for e in manifest["trace"]["episodes"]] != seeds):
        raise ValueError("Require reproducible failure of seed 100058 and 100 frozen stable pickup setups")
    record = dict(schema="mem0-stable-pickup-v1", manifest_sha256=before, method_sha256=sources[SCAN.name],
                  wrapper_sha256=sources[HERE.name], pickup_sha256=sources[pickup.HERE.name],
                  excluded=excluded, reserve=reserve)
    return manifest, record


def _check_setup(seed, actual, expected):
    if actual["choices"] != expected["choices"]:
        raise ValueError(f"Pickup object choices differ from preflight at seed {seed}")
    poses, reference = actual["poses"], expected["poses"]
    if not poses or poses.keys() != reference.keys():
        raise ValueError(f"Pickup pose set differs from preflight at seed {seed}")
    for name, pose in poses.items():
        if trace._pose_difference(pose, reference[name]) > trace.POSE_ATOL:
            raise ValueError(f"Pickup {name} pose differs from preflight at seed {seed}")


def _check_runtime(info, manifest):
    expected = manifest["trace"]
    if (info["task"] != TASK or any(info[k] != manifest["runtime"][k] for k in ("torch", "device", "cuda"))
            or any(info["trace"][k] != expected[k] for k in ("schema", "task", "model_files"))):
        raise ValueError("Pickup runtime or model enumeration differs from preflight")


def verify_setups(info, manifest):
    """Independently compare every executed reset with the preflight, CPU only."""
    _check_runtime(info, manifest)
    actual = info["trace"]["episodes"]
    planned = manifest["trace"]["episodes"]
    if any([r["seed"] for r in rows] != manifest["seeds"] for rows in (actual, planned)):
        raise ValueError("Pickup trace changed the frozen schedule")
    for a, b in zip(actual, planned):
        _check_setup(a["seed"], a["setup"], b["setup"])


def _install(namespace, audit, manifest, record):
    import torch
    from scripts.evaluate.native_rmbench_stability import _snapshot, _fingerprint

    audit["cuda"] = str(torch.version.cuda)
    _check_runtime(audit, manifest)
    profile = json.loads((Path(os.environ[resume.KEY]) / "identity.json").read_bytes())
    if (profile["seeds"] != manifest["seeds"] or profile["provenance"]["stability"] != record
            or profile["task"] != TASK or Path(profile["command"]["argv"][2]).resolve() != HERE):
        raise ValueError("Attempt does not belong to this frozen pickup manifest and wrapper")
    pickup._install(_ORIGINAL_INSTALL, namespace, audit)
    evaluate = namespace["eval_policy"]
    expected = {r["seed"]: r["settled"] for r in manifest["scans"][0]["rows"] if r["stable"]}

    def checked(name, env, *args, **kwargs):
        setup = env.setup_demo

        def observe(*a, **kw):
            seed = kw["seed"]
            if seed not in expected:
                raise ValueError(f"Unscheduled pickup seed {seed}")
            result = setup(*a, **kw)
            _fingerprint(_snapshot(env), expected[seed], manifest["trace"]["model_files"])
            return result

        with pickup._replace(env, "setup_demo", observe):
            result = evaluate(name, env, *args, **kwargs)
        verify_setups(audit, manifest)
        return result

    namespace["eval_policy"] = checked


_ORIGINAL_INSTALL = resume.install_resume


def _load(path, cache):
    released, report = fifo.audit(cache)
    if report != json.loads(fifo.RECEIPT.read_bytes()):
        raise ValueError("Unexpected reference release")
    return binding(path, released[TASK])


def main():
    if not resume._fixed():
        raise ValueError("Set RM_FIXED_SEEDS=1 for stable pickup replay")
    child = sys.argv[1:2] == ["--config"]
    if child:
        if not os.environ.get(resume.KEY):
            raise ValueError("Stable pickup requires the verified fixed-seed launcher")
        path, cache = Path(os.environ[MANIFEST]), Path(sys.argv[2]).parent
    else:
        parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False, add_help=False)
        parser.add_argument("--manifest", type=Path, required=True)
        parser.add_argument("--cache", type=Path, default=Path("build/native_bench/released"))
        parser.add_argument("--out", type=Path, required=True)
        parser.add_argument("--task", choices=(TASK,), required=True)
        parser.add_argument("--execute", action="store_true")
        options, rest = parser.parse_known_args()
        if options.execute and not os.environ.get("SLURM_JOB_ID"):
            raise ValueError("Executing stable pickup requires the Slurm resume launcher")
        path, cache = options.manifest.absolute(), options.cache.resolve()
    manifest, record = _load(path, cache)
    method = resume._method
    sources = _sources()

    def identity(selector):
        return {**method(selector), **sources}

    with pickup._replace(resume, "_method", identity):
        if child:
            from scripts.evaluate import native_rmbench_deploy as deploy

            def install(namespace, audit):
                _install(namespace, audit, manifest, record)

            with pickup._replace(resume, "install_resume", install):
                return deploy.main()

        command = fifo.command
        launch = resume.run_resumable

        def launcher(task, *args, **kwargs):
            if task != TASK:
                raise ValueError("Expected observe_and_pickup")
            argv = command(task, *args, **kwargs)
            argv[2] = str(HERE)
            return argv

        def scheduled(run, root, out, task, argv, released, selector, provenance):
            if (task != TASK or list(released) != manifest["published_seeds"]
                    or Path(argv[2]) != HERE or _sources() != sources):
                raise ValueError("Stable pickup launcher identity changed")
            previous = os.environ.get(MANIFEST)
            os.environ[MANIFEST] = str(path)
            try:
                launch(run, root, out, task, argv, manifest["seeds"], selector, dict(provenance, stability=record))
            finally:
                if previous is None:
                    del os.environ[MANIFEST]
                else:
                    os.environ[MANIFEST] = previous
            verify_setups(json.loads((out/"deployment.json").read_bytes()), manifest)

        print("Frozen pickup schedule", json.dumps(record, sort_keys=True), flush=True)
        args = [sys.argv[0], "--task", TASK, "--cache", str(cache), "--out", str(options.out), *rest]
        if options.execute:
            args.append("--execute")
        with pickup._replace(fifo, "command", launcher), pickup._replace(resume, "run_resumable", scheduled), \
                pickup._replace(sys, "argv", args):
            return fifo.main()


if __name__ == "__main__":
    main()
