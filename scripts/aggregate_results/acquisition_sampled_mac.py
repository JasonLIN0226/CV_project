"""Score complete Apple GPU replications of the observed-cost sampled gradient comparison."""
from pathlib import Path
import sys

import numpy as np
import torch

from scripts.aggregate_results import acquisition_implementation as I
from scripts.train_scorer import acquisition_sampled_mac as T

H, M, A = I.H, I.M, I.M.A
V = "v5c"


def pair(seed, expected, val, basis):
    actor = H.SEEDS[seed]
    path = T.OUT/V/f"sampled_{seed}.json"
    folder = T.CACHE/V/f"reader_{seed}"
    packet = H.read(path)
    fit, prior = packet["fit"], expected["fit"]
    signature, other = fit["signature"], prior["signature"]
    for key in ("variant", "seed", "selector", "torch", "train", "gpu", "origin", "frozen"):
        H.check(signature[key] == other[key], key)
    H.check(signature["code"] == T.sources() and signature["protocol"] == H.digest(T.OUT/"protocol.md"),
            "code or protocol")
    H.check(set(fit["arms"]) == set(packet["scores"]) == {T.ARM}, "coverage")
    initial, count, order = M.initialization(actor)
    info = fit["arms"][T.ARM]
    H.check(info["initial_sha256"] == prior["arms"][M.OBS]["initial_sha256"] == initial
            and fit["order_sha256"] == prior["order_sha256"] == order
            and info["parameters"] == count and info["updates"] == 1350 and info["paths"] == 16
            and info["uniform_seed"] == actor+51000 and info["sampled_paths"] == 16*64*1350
            and len(info["mse"]) == 30 and np.isfinite(info["mse"]).all() and info["seconds"] > 0, "fit")
    H.check(0 <= fit["gradient_max_difference"] <= 1e-12 and
            all(0 <= fit["parity"][T.ARM][key] < np.inf for key in ("gradient", "loss")), "parity")
    H.check(H.digest(folder/(T.ARM+".pt")) == info["sha256"] and
            H.read(folder/(T.ARM+".json")) == dict(signature=signature, entry=info), "frozen checkpoint")
    H.table(fit["observed"], True)
    H.table(packet["validation_tables"])
    M.verify_scores(packet["scores"], val["q"].numpy())
    ref = M.T.OUT/V/f"targets_{seed}.json"
    exact = H.read(ref)
    H.check(H.digest(ref) == expected["targets_sha256"] and
            packet["families"] == exact["families"] == H.FAMILIES and
            packet["development"] == exact["development"], "matched episodes")
    models, _ = M.X.T.restore(M.S.DATA/M.X.T.SOURCE/V, seed, "cpu")
    arm_scores = exact["scores"][M.OBS], packet["scores"][T.ARM]
    peak = 0.
    for scores in arm_scores:
        result = I.replay(val, basis, models, scores["kept"])
        H.close(result, scores["terminal"], "terminal replay", 5e-5)
        peak = max(peak, float(np.abs(result-scores["terminal"]).max()))
    return arm_scores, dict(world=seed, selector=actor, sampled_sha256=H.digest(path),
                            exact_sha256=H.digest(ref), fit=fit, max_final_error=peak)


def main():
    sys.addaudithook(M.guard)
    ctrl = M.aggregate(V, M.ORDER)
    root = M.S.DATA/M.X.T.SOURCE/V
    val, b = [A.load(root/(x+".pt"), "cpu") for x in ("validation", "bases")]
    fits = [pair(seed, expected, val, b) for seed, expected in zip(M.ORDER, ctrl["data"]["fits"])]
    draws = np.random.default_rng(65433).integers(0, 32, (20000, 32))
    data, lines = {}, []
    for key, name in M.METRICS.items():
        scores = np.asarray([[s[key] for s in pair_scores] for pair_scores, _ in fits])
        delta = scores[:, 0]-scores[:, 1]
        row = M.H.paired(delta.reshape(3, 32, 3).mean(-1), draws)
        data[key] = dict(exact=scores[:, 0].mean(), sampled=scores[:, 1].mean(), contrast=row)
        seed_diff = ", ".join(f"{v:+.5f}" for v in row["seed_diff"])
        lines.append(f"| {name} | {data[key]['exact']:.6f} | {data[key]['sampled']:.6f} | "
                     f"{H.interval(row)} | {seed_diff} |")
    c = data["mixed"]["contrast"]
    decision = ("favors exact credit" if c["hi"] < 0 else
                "favors sampled credit" if c["lo"] > 0 else "is inconclusive")
    result = dict(primary=decision, data=data, checks=[f[1] for f in fits], draws=20000,
                  bootstrap=65433, seed_pairs=ctrl["seed_pairs"], script=H.digest(Path(__file__)))
    out, md = T.OUT/"summary.json", T.OUT/"results.md"
    if out.exists() or md.exists():
        raise FileExistsError("Preserving saved comparisons")
    text = ["# Local Apple GPU comparison of exact and sampled credit", "",
            f"The primary greedy mixed comparison {decision}. [Protocol](protocol.md) · [Checks](summary.json)", "",
            "Same frozen world model, random initialization, observed-future target, mixed training, 1,350 updates "
            "and two stored frames. Sampling uses 16 independent paths per history. Both evaluate all logits. "
            "Training used MPS and evaluation used CPU. The H200 panel shares data and is reported separately.", "",
            "| MSE | Exact | Sampled | Exact − sampled [95%] | By world-model seed 29, 43, 17 |",
            "|---|---:|---:|---:|---:|", *lines, "",
            "Each family averages three matched seed pairs and three siblings. Intervals condition on these fits "
            "and use 20,000 common resamples of 32 development families. These are forecast errors on distractors. "
            "No actions were evaluated.", ""]
    M.X.write_json(out, result)
    md.write_text("\n".join(text))
    print(md)


if __name__ == "__main__":
    main()
