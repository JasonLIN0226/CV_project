"""Score the paired content gates and prepare a candidate manifest after exact validation replay."""
import os
from pathlib import Path

import numpy as np
import torch

from scripts.evaluate import acquisition_pusht_content as C
from scripts.evaluate.acquisition_content_control import ROOT, FILES, Study, read, sha, verify, write_json
from scripts.encode.acquisition_content_replication import P, cpu_model

A = C.A


def sources():
    return {name: sha(ROOT / name) for name in FILES}


def frozen_paths(run):
    dev = read(run.original / "development.json")
    if not dev["replay_passed"] or dev["config"] != run.cfg:
        raise ValueError("Original rehearsal is missing or incompatible")
    paths, hashes = {}, {}
    for entry in dev["fits"]:
        seed, target = entry["seed"], entry["hashes"]
        location = Path("v5c") / f"reader_{seed}"
        paths[seed] = {
            "model": Path(run.cfg["world_model"]) / location / "reader.pt",
            "original": Path(run.cfg["world_model"]) / location / "selector.pt",
            "observed": Path(run.cfg["selector"]) / location / "selector.pt",
            "imitation": Path(run.cfg["imitation"][str(seed)]) / location / "selector.pt",
        }
        hashes.update({str(path): target[k] for k, path in paths[seed].items()})
    hashes[str(Path(run.cfg["world_model"]) / "v5c" / "bases.pt")] = dev["hashes"]["bases.pt"]
    if list(paths) != list(A.SEEDS) or len(hashes) != 13:
        raise ValueError("Incomplete frozen models")
    for path, digest in hashes.items():
        verify(run.work / path, digest)
    return paths, hashes


def models(run, files, hashes):
    weights = A.load(run.work / files["model"], "cpu")
    result = []
    for name in ("recent", "full", "empty"):
        model = A.Reader(name != "recent")
        model.load_state_dict(weights[name])
        result.append(model.eval().requires_grad_(False))
    for key in ("observed", "imitation", "original"):
        path = files[key]
        result.append(C.scorer(run.work / path, hashes[str(path)]))
    return result


def project_and_score():
    """Keep the original thread counts on one CPU allocation, including during fresh scoring."""
    run = Study("cpu_replay")
    collect = run.previous("collect")
    extracted = run.previous("extract")
    if (extracted["details"]["parent"] != sha(run.out / "collect.json")
            or collect["files"]["raw.npz"] != extracted["details"]["raw"]):
        raise ValueError("Input provenance mismatch")
    if int(os.environ["SLURM_CPUS_PER_TASK"]) != 8:
        raise ValueError("The combined CPU pass requires eight allocated cores")
    torch.set_num_threads(8)
    if torch.get_num_threads() != 8:
        raise RuntimeError("Incorrect projection thread count")
    run.runtime(dict(torch=str(torch.__version__), numpy=np.__version__, device="cpu",
                     capability=torch.backends.cpu.get_cpu_capability(), cpu=cpu_model(),
                     projection_threads=8, scoring_threads=4))
    verify(ROOT / "scripts/encode/acquisition_content_replication.py", extracted["signature"]["script"])
    verify(ROOT / "scripts/prepare_data/acquisition_content_replication.py", collect["signature"]["script"])
    root = run.work / run.cfg["world_model"] / "v5c"
    rehearsal = read(run.original / "development.json")
    verify(root / "bases.pt", rehearsal["hashes"]["bases.pt"])
    data = A.load(run.staged / "ijepa.pt", "cpu")
    q, z, a = data["q"], data["z"], data["a"]
    if q.shape != (96,) or z.shape != (96, int(q.max())+13, 5120) or a.shape != (96, int(q.max())+12, 2):
        raise ValueError("Unexpected projection inputs")
    packed = P.transform(q, z, a, A.load(root / "bases.pt", "cpu"), validation=True)
    if run.dev:
        verify(root / "validation.pt", rehearsal["hashes"]["validation.pt"])
        orig = A.load(root / "validation.pt", "cpu")
        if set(packed) != set(orig):
            raise ValueError("Changed projection fields")
        for key in packed:
            torch.testing.assert_close(packed[key], orig[key], rtol=0, atol=0)
    torch.set_num_threads(4)
    if torch.get_num_threads() != 4:
        raise RuntimeError("Incorrect scoring thread count")
    evaluate(run, packed, "extract", "cpu_replay_outcomes.json")


def score():
    run = Study("score")
    if not run.dev:
        raise PermissionError("The original host-specific check is validation only")
    collect = run.previous("collect")
    extracted = run.previous("extract")
    encoded = run.previous("encode")
    if (encoded["details"]["parent"] != sha(run.out / "extract.json")
            or extracted["details"]["parent"] != sha(run.out / "collect.json")
            or extracted["files"]["ijepa.pt"] != encoded["details"]["inputs"]
            or collect["files"]["raw.npz"] != extracted["details"]["raw"]):
        raise ValueError("Input provenance mismatch")
    run.runtime(dict(torch=str(torch.__version__), numpy=np.__version__, device="cpu", threads=torch.get_num_threads(),
                     capability=torch.backends.cpu.get_cpu_capability(), cpu=cpu_model()))
    packed = A.load(run.staged / "features.pt", "cpu")
    evaluate(run, packed, "encode", "outcomes.json")


def evaluate(run, packed, parent, name):
    paths, hashes = frozen_paths(run)
    b = A.load(run.work / run.cfg["world_model"] / "v5c" / "bases.pt", "cpu")
    if packed["q"].shape != (96,) or b["mean"].numel() != run.cfg["features"]:
        raise ValueError("Unexpected evaluation dimensions")
    groups = [f"{run.mode}_{i//3:03d}" for i in range(96)]
    ids, donors = C.sibling_indices(groups)
    outputs = []
    for seed, files in paths.items():
        loaded = models(run, files, hashes)
        result = dict(seed=seed)
        for clock, offset in run.cfg["clocks"].items():
            suffix = "_control" if offset else ""
            d = dict(p=packed["p"], actions=packed["actions"], q=packed["q"]+offset,
                     **{key: packed[key+suffix] for key in ("target", "y", "squared")})
            result[clock] = C.score(d, b, loaded, donors)
        outputs.append(result)
    stats = C.aggregate(outputs, ids, run.cfg)
    if run.dev:
        rehearsal = read(run.original / "development.json")
        for previous, actual in zip(rehearsal["fits"], outputs):
            if actual != {k: v for k, v in previous.items() if k != "hashes"}:
                raise ValueError("Development replay changed a score or a greedy selection")
        if stats != rehearsal["readout"] or donors.tolist() != rehearsal["donors"]:
            raise ValueError("Development paired inference mismatch")
    outcome = dict(scope=run.mode, groups=groups, donors=donors.tolist(), outputs=outputs, readout=stats)
    target = run.staged / name
    if target.exists():
        raise FileExistsError(target)
    write_json(target, outcome)
    run.save(dict(parent=sha(run.out / (parent+".json")), exact_replay=run.dev, weights=hashes,
                  readout=stats, episodes=96, seed_pairs=run.cfg["seeds"]), [target.name])
    if not run.dev:
        write_json(run.out / "outcomes.json", outcome)
        development = C.render(dict(readout=stats, replay_passed=True)).splitlines()
        header = ["# Independent v5c forecast-content test under the fixed protocol", "",
                  "Results use 32 newly generated physical families and all three fitted seed pairs. "
                  "Intervals are conditional on those fits. The earlier query is a mandatory adverse-effect check.", "",
                  "[Approved design](../plan.md) · [Paired episode outcomes](outcomes.json)", ""]
        (run.out / "results.md").write_text("\n".join(header+development[8:])+"\n")


def candidate(combined):
    run = Study("candidate_cpu" if combined else "manifest")
    if not run.dev:
        raise PermissionError("Preparing a lock requires a completed development replay")
    ordered = [("collect", "prepare_data"), ("extract", "encode")]
    ordered.extend([("cpu_replay", "evaluate")] if combined else [("encode", "encode"), ("score", "evaluate")])
    stages = {k: run.previous(k) for k, _ in ordered}
    for key, folder in ordered:
        verify(ROOT / "scripts" / folder / "acquisition_content_replication.py", stages[key]["signature"]["script"])
    if stages["collect"]["details"]["matched_original"] != 96:
        raise ValueError("Missing successful replay checks")
    for (previous, _), (key, _) in zip(ordered, ordered[1:]):
        details = stages[key]["details"]
        if details["exact_replay"] is not True or details["parent"] != sha(run.out / (previous+".json")):
            raise ValueError("Missing successful replay checks")
    _, hashes = frozen_paths(run)
    last = stages[ordered[-1][0]]["details"]
    if hashes != last["weights"] or last["readout"] != read(run.original / "development.json")["readout"]:
        raise ValueError("Replay weight mismatch")
    if not combined:
        run.save(dict(status="supplemental validation only", exact_replay=True,
                      stages={k: sha(run.out / (k+".json")) for k in stages}), [])
        return
    receipt = run.home / "candidate.json"
    if receipt.exists() or (run.home / "approval.json").exists():
        raise FileExistsError("Preserve the proposed or approved manifest")
    lock = dict(scope="single fresh v5c terminal content test", replay_passed=True, design=run.cfg,
                weights=hashes, sources=sources(), evidence={f"validation/{k}.json": sha(run.out / (k+".json"))
                                                            for k in stages},
                runtime={k: s["signature"]["runtime"] for k, s in stages.items()})
    write_json(receipt, lock)
    run.save(dict(candidate_sha256=sha(receipt), status="awaiting independent approval"), [])
    print("Candidate digest", sha(receipt))


if __name__ == "__main__":
    combined = os.environ.get("A6_CPU_REPLAY") == "1"
    if os.environ.get("A6_BUILD_MANIFEST") == "1":
        candidate(combined)
    elif combined:
        project_and_score()
    else:
        score()
