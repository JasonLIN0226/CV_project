"""Paired development check of the cold mixed PushT target effect on two implementations."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

from scripts.aggregate_results import acquisition_learned_mac as M
from scripts.aggregate_results import check_pusht_panels_20261213 as H

ARMS = (M.OBS, M.IMIT)
DEVICES = ("H200", "Mac")
METRICS = ("mixed", "early", "terminal")


def matched(version, seeds):
    available = {s for s in H.SEEDS if all((root/version/f"targets_{s}.json").is_file()
                                           for root in (M.T.OUT, H.LEARNED))}
    if not seeds or len(set(seeds)) != len(seeds) or set(seeds) != available:
        raise ValueError(f"Specify all shared seeds exactly once. Currently available {sorted(available)}")


def check_h200(version, seed, packet, old, mac, q):
    fit, local = packet["fit"], mac["fit"]
    sig, ref = fit["signature"], local["signature"]
    train = ref["train"]
    shared = [M.T.H.__file__, *M.T.H.sources()]
    files = [str(Path(f).resolve().relative_to(M.S.ROOT)) for f in shared]
    code = {f: ref["code"][f] for f in files}
    wrapper = "scripts/train_scorer/acquisition_learned.py"
    code[wrapper] = H.digest(M.S.ROOT/wrapper)
    prior = hashlib.sha256((json.dumps(old["fit"])+"\n").encode()).hexdigest()
    H.check((sig["version"], sig["seed"], sig["selector"], sig["arm"], sig["device"]) ==
            (version, seed, H.SEEDS[seed], "targets", "NVIDIA H200"), "H200 identity")
    H.check(sig["protocol"] == H.digest(H.LEARNED/"protocol.md") and sig["crossover"] == prior
            and sig["code"] == code and sig["torch"] == old["fit"]["signature"]["torch"], "H200 provenance")
    H.check(sig["world"] == ref["origin"] and sig["train"] == train["input_sha256"]
            and sig["basis"] == train["basis_sha256"] and packet["development"] == old["development"]
            and packet["families"] == H.FAMILIES, "paired inputs and family order")
    H.check(fit["order_sha256"] == local["order_sha256"], "minibatch order")
    H.table(fit["observed"], True)
    H.table(packet["validation_tables"])
    im = fit["imitation"]
    H.check(im["pairs"] == fit["observed"]["pairs"] and
            im["full_reference_calls"] == im["pair_checks"] == train["queries"], "imitation coverage")
    for arm in ARMS:
        a, b = fit["arms"][arm], local["arms"][arm]
        H.check(a["updates"] == b["updates"] and a["parameters"] == b["parameters"]
                and a["initial_sha256"] == b["initial_sha256"] and a["actual_mac"] == H.MAC
                and len(a["sha256"]) == 64 and len(a["mse"]) == 30 and np.isfinite(a["mse"]).all(),
                "matched starts and updates")
    scores = {k: packet["scores"][k] for k in ARMS}
    M.verify_scores(scores, q)
    return scores


@torch.no_grad()
def replay(val, basis, models, kept):
    q, idx = val["q"], torch.as_tensor(kept)
    rows = torch.arange(len(q))
    mask = torch.ones_like(idx, dtype=torch.bool)
    base, adapter = models
    ctx = M.A.context(val, rows, q)
    pred = base(ctx) + adapter(ctx, M.A.slots(val, rows, q, idx, mask), mask)
    decoded = pred.double() @ basis["basis"].double().T + basis["offset"].double()
    return (decoded-val["target"].double()).square().mean((-1, -2)).numpy()


def pair(version, seed, root, val, basis):
    old = H.source(version, seed)
    clocks = dict(train=old["fit"]["signature"]["train"], validation=old["development"])
    q = val["q"].numpy()
    local, _, mac = M.load(version, seed, H.FAMILIES, q, clocks)
    file = H.LEARNED/version/f"targets_{seed}.json"
    packet = H.read(file)
    cluster = check_h200(version, seed, packet, old, mac, q)
    models, _ = M.X.T.restore(root, seed, "cpu")
    worst = 0.
    for scores in (cluster, local):
        for arm in ARMS:
            result = scores[arm]
            error = replay(val, basis, models, result["kept"])
            H.close(error, result["terminal"], "greedy final replay", 5e-5)
            worst = max(worst, float(np.max(np.abs(error-result["terminal"]))))
    different = {arm: int(np.any(np.asarray(cluster[arm]["kept"]) != local[arm]["kept"], axis=1).sum())
                 for arm in ARMS}
    check = dict(seed=seed, mac_sha256=mac["targets_sha256"], h200_sha256=H.digest(file),
                 crossover_sha256=mac["crossover_sha256"], order_sha256=mac["fit"]["order_sha256"],
                 initial_sha256=mac["fit"]["arms"][M.OBS]["initial_sha256"], final_pair_changes=different,
                 max_final_error=worst, h200_torch=packet["fit"]["signature"]["torch"], mac_torch=str(torch.__version__))
    return (cluster, local), check


def compare(pairs):
    draws = np.random.default_rng(65433).integers(0, 32, (20000, 32))

    def interval(x):
        family = x.reshape(len(pairs), 32, 3).mean((0, 2))
        lo, hi = np.percentile(family[draws].mean(axis=1), [2.5, 97.5])
        return dict(diff=family.mean(), lo=lo, hi=hi, by_seed=x.mean(1).tolist(), by_family=family.tolist())

    result = {}
    for metric in METRICS:
        x = np.array([[[device[k][metric] for k in ARMS] for device in pair_] for pair_ in pairs])
        H.check(x.shape == (len(pairs), 2, 2, 96) and np.isfinite(x).all(), "matched episode scores")
        delta = x[:, :, 0]-x[:, :, 1]
        result[metric] = dict(H200=interval(delta[:, 0]), Mac=interval(delta[:, 1]),
                              interaction=interval(delta[:, 1]-delta[:, 0]))
    return result


def analyze(version, seeds):
    matched(version, seeds)
    root = M.S.DATA/M.X.T.SOURCE/version
    dev = H.read(H.BASE/version/"validation_clocks.json")
    H.check(H.read(root/"groups.json") == H.FAMILIES and H.digest(root/"validation.pt") == dev["input_sha256"]
            and H.digest(root/"bases.pt") == dev["basis_sha256"], "staged evaluation assets")
    val, basis = [M.A.load(root/name, "cpu") for name in ("validation.pt", "bases.pt")]
    pairs, checks = zip(*(pair(version, s, root, val, basis) for s in seeds))
    return dict(version=version, seed_pairs=[[s, H.SEEDS[s]] for s in seeds], exploratory=True,
                checks=checks, families=H.FAMILIES[::3], bootstrap=65433, draws=20000,
                results=compare(pairs), script_sha256=H.digest(Path(__file__)))


def render(report, filename):
    rows, seeds, checks = report["results"], report["seed_pairs"], report["checks"]
    keys = (*DEVICES, "interaction")
    title = "Complete" if len(seeds) == 3 else "Interim"
    lines = [f"# {title} implementation check · {M.NAMES[report['version']]}", "",
             f"[Paired data]({filename}) · [Mac protocol](protocol.md) · "
             "[H200 protocol](../acquisition_learned_20261213/protocol.md)", "",
             f"{len(seeds)} of 3 seed pairs. Δ is greedy forecast MSE after observed-future training minus "
             "full-prefix imitation, both from a shared random start with mixed training. Negative Δ favors "
             "observed futures. The interaction subtracts the H200 Δ from the Mac Δ within each episode and seed.", "",
             "| Evaluation | H200 Δ [95%] | Mac Δ [95%] | Interaction [95%] |", "|---|---:|---:|---:|"]
    for metric, values in rows.items():
        lines.append(f"| {M.METRICS[metric]} | " + " | ".join(H.interval(values[k]) for k in keys) + " |")
    lines += ["", "| World model / selector | Mixed H200 Δ | Mixed Mac Δ | Interaction | "
              "Changed final pairs of 96, observed / imitation |", "|---|---:|---:|---:|---:|"]
    for i, (s, actor) in enumerate(seeds):
        changes = checks[i]["final_pair_changes"]
        values = " | ".join(f"{rows['mixed'][k]['by_seed'][i]:+.6f}" for k in keys)
        lines.append(f"| {s} / {actor} | {values} | {changes[M.OBS]} / {changes[M.IMIT]} |")
    lines += ["", "Mixed averages final and mean earlier error equally, each using +6 and +12. The 20,000 "
              "paired bootstrap draws resample the same 32 development families after averaging three siblings "
              "and matched seeds within family. These exploratory intervals condition on the fits.", "",
              f"CPU rescoring of the saved final pairs differed by at most {max(c['max_final_error'] for c in checks):.3g} "
              "MSE. Earlier scores come from the recorded greedy trajectories. H200 checkpoint hashes are reported "
              "by the cluster job. Mac checkpoints were verified locally.", "",
              f"H200 uses PyTorch {checks[0]['h200_torch']}. Mac uses PyTorch {checks[0]['mac_torch']} with MPS "
              "training and CPU scoring. Recurrence batching also differs. The interaction cannot isolate hardware. "
              "An interval containing zero does not establish equivalence.", ""]
    return "\n".join(lines)


def write(version, seeds):
    stem = M.T.OUT/f"implementation_{version}_{len(seeds)}"
    js, md = stem.with_suffix(".json"), stem.with_suffix(".md")
    if js.exists() or md.exists():
        raise FileExistsError(stem)
    result = analyze(version, seeds)
    text = render(result, js.name)
    payload = json.dumps(result, allow_nan=False)
    with js.open("x") as f:
        f.write(payload+"\n")
    with md.open("x") as f:
        f.write(text)
    print(md)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", choices=H.VERSIONS, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, choices=H.SEEDS, required=True)
    args = parser.parse_args()
    sys.addaudithook(M.guard)
    write(args.version, args.seeds)
