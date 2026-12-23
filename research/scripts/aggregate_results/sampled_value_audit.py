"""Audit deletion scores on frozen policies by replaying three single-decision forks."""
import argparse
from importlib import import_module
import json
from pathlib import Path

import numpy as np
import torch

from scripts.aggregate_results.unified_retention import check, digest, read
from scripts.train_scorer import sampled_value as sv


CELLS = ("fetch/pickup", "libero/precision", "libero/delivery")
MODES = ("ac", "fqi", "corrected")


def restore(root, cell, name, seed, data, sources):
    folder = root / "fits" / name / str(seed)
    meta = read(folder / "scores.json")
    check((meta["env"] + "/" + meta["variant"], meta["name"], meta["seed"]) == (cell, name, seed),
          f"Wrong fit at {folder}")
    check(meta["sources"] == sources and meta["budget"] == data.budget,
          f"Source or budget mismatch at {folder}")
    check(meta["train_units"] == data.groups[data.train_ids].unique().tolist(),
          f"Training split mismatch at {folder}")
    if "manifest_sha256" in meta:
        check(meta["manifest_sha256"] == data.manifest_sha256, f"Dataset mismatch at {folder}")

    def network(key):
        path = folder / (key + ".pt")
        check(digest(path) == meta[key], f"Changed weights at {path}")
        net = sv.Survivor(meta["feature_dim"])
        net.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        return net.eval().requires_grad_(False)

    policy = network("policy")
    critic = policy if name == "fqi" else network("critic")
    path = folder / "records.npz"
    check(digest(path) == meta["records"], f"Changed predictions at {path}")
    with np.load(path, allow_pickle=False) as saved:
        for key, expected in (("row", data.eval_ids), ("group", data.groups[data.eval_ids]),
                              ("steps", data.steps[data.eval_ids])):
            np.testing.assert_array_equal(saved[key], expected.numpy())
        reference = {key: torch.from_numpy(saved[key]) for key in ("kept", "risk")}
    receipt = {key: meta[key] for key in ("policy", "critic", "records", "job") if key in meta}
    receipt["scores"] = digest(folder / "scores.json")
    return policy, critic, meta["config"]["tau"], reference, receipt


def survivors(pool, drop):
    slots = torch.arange(pool.size(1) - 1)
    return pool.gather(1, slots + (slots >= drop[:, None]).long())


@torch.no_grad()
def forks(data, rows, steps, clocks, policy, critic, tau):
    """Follow one prefix. Force only the audited action and use the same deployment rule thereafter."""
    def decision(ids, memory, t, audit=False):
        clock = torch.full_like(ids, t)
        pool = torch.cat((memory, (clock + data.budget)[:, None]), 1)
        x = data.features(ids, clock, pool)
        score = policy(x, clock, pool)
        logits = -score / tau if policy is critic else score
        drop = logits.argmax(1)
        if audit:
            values = score if policy is critic else critic(x, clock, pool)
            return pool, drop, values
        return survivors(pool, drop)

    kept = torch.arange(data.budget).expand(len(rows), -1)
    predictions, choices, endings = [], [], []
    for t in range(steps):
        if t not in clocks:
            kept = decision(rows, kept, t)
            continue
        pool, drop, values = decision(rows, kept, t, audit=True)
        predictions.append(values)
        choices.append(drop)
        branches = []
        for action in range(pool.size(1)):
            branch = survivors(pool, torch.full_like(rows, action))
            for later in range(t+1, steps):
                branch = decision(rows, branch, later)
            branches.append(branch)
        endings.append(torch.stack(branches, 1))
        kept = survivors(pool, drop)
    return torch.stack(predictions), torch.stack(choices), torch.stack(endings)


@torch.no_grad()
def replay(data, positions, steps, clocks, policy, critic, tau, reference):
    rows = data.eval_ids[positions]
    batches = [forks(data, batch, steps, clocks, policy, critic, tau)
               for batch in rows.split(sv.base.BATCH)]
    q, act, final = (torch.cat(blocks, dim=1) for blocks in zip(*batches, strict=True))
    check(torch.isfinite(q).all().item(), "Nonfinite critic values")
    ids = rows[None, :, None, None].expand(*final.shape[:-1], 1)
    keys = torch.cat((ids, final), -1).flatten(0, 2)
    unique, index = torch.unique(keys, dim=0, return_inverse=True)
    cost = data.cost(unique[:, 0], torch.full_like(unique[:, 0], steps-1), unique[:, 1:])
    loss = cost[index].view_as(q)
    # The fork matching the original decision must reproduce the saved deployment.
    r = torch.arange(len(rows))
    c = torch.arange(len(clocks))[:, None]
    check(torch.equal(final[c, r, act], reference["kept"][positions].expand(len(clocks), -1, -1)),
          "Forced policy action failed to reproduce the saved final memory")
    torch.testing.assert_close(loss[c, r, act], reference["risk"][positions].expand_as(act),
                               atol=1e-6, rtol=0)
    work = dict(requests=len(keys), scored_memories=len(unique), callback_batches=1)
    return (q.double(), act, loss.double()), work


def metrics(q, act, loss):
    q, act, loss = q.flatten(0, 1), act.flatten(), loss.flatten(0, 1)
    idx = torch.arange(len(act))
    greedy = q.argmin(1)
    optimum = loss.amin(1)
    mixed = loss.amax(1) > optimum
    policy_cost, critic_cost = loss[idx, act], loss[idx, greedy]
    i, j = torch.triu_indices(q.size(1), q.size(1), 1)
    pred, actual = q[:, i] - q[:, j], loss[:, i] - loss[:, j]
    error = (pred - actual).abs()
    unequal = actual != 0
    rank = torch.sign(pred) * torch.sign(actual)

    def mean(x):
        return x.double().mean().item() if x.numel() else None

    return dict(decisions=len(act), nontrivial=int(mixed.sum()), pairs=actual.numel(),
                unequal_pairs=int(unequal.sum()), relative_mae=mean(error),
                unequal_mae=mean(error[unequal]), rank_accuracy=mean((rank[unequal]+1)/2),
                critic_best=mean(critic_cost == optimum), policy_best=mean(policy_cost == optimum),
                critic_best_nontrivial=mean((critic_cost == optimum)[mixed]),
                policy_best_nontrivial=mean((policy_cost == optimum)[mixed]),
                policy_critic_agreement=mean(act == greedy),
                critic_regret=mean(critic_cost - optimum), policy_regret=mean(policy_cost - optimum),
                policy_minus_critic=mean(policy_cost - critic_cost),
                predicted_gap=mean(q[idx, act] - q[idx, greedy]))


def summarize(root, cell, names):
    check(len(names) == len(set(names)), "Duplicate methods")
    env, variant = cell.split("/")
    adapter = import_module("scripts.train_scorer.unified_" + env)
    modules = (sv, adapter, sv.base, sv.tuned, sv.base.sampler)
    sources = {Path(m.__file__).name: digest(Path(m.__file__)) for m in modules}
    data = adapter.load(variant, 17, torch.device("cpu"))
    groups = data.groups[data.eval_ids]
    check(not torch.isin(groups, data.groups[data.train_ids]).any(), "Overlapping fixture groups")
    n, size = (64, 128) if env == "fetch" else (16, 4)
    fixtures = groups.unique()
    check(len(fixtures) == n and torch.equal(groups, fixtures.repeat_interleave(size)),
          "Unexpected evaluation fixture layout")
    positions = torch.arange(len(groups)).view(n, size)[:, :4].flatten()
    steps, = data.steps[data.eval_ids].unique().tolist()
    w = data.weights(steps)
    check(steps >= 3 and w[-1] == 1 and not w[:-1].any(), "Expected only terminal cost")
    clocks = (0, steps//2, steps-1)
    report = dict(cell=cell, steps=steps, clocks=clocks, fixtures=n, rows=data.eval_ids[positions].tolist(),
                  audit_source=digest(Path(__file__)), sources=sources, methods={})
    if env == "fetch":
        report["archives"] = dict(train=adapter.TRAIN, test=adapter.TEST)
    else:
        report["manifest_sha256"] = data.manifest_sha256
    for name in names:
        seeds, blocks = {}, []
        for seed in sv.base.SEEDS:
            policy, critic, tau, reference, receipt = restore(root, cell, name, seed, data, sources)
            arrays, work = replay(data, positions, steps, clocks, policy, critic, tau, reference)
            seeds[str(seed)] = dict(receipt=receipt, work=work, metrics=metrics(*arrays))
            blocks.append(arrays)
        pooled = [torch.cat(items, dim=1) for items in zip(*blocks, strict=True)]
        by_clock = {str(t): metrics(*(x[i:i+1] for x in pooled)) for i, t in enumerate(clocks)}
        work = {k: sum(s["work"][k] for s in seeds.values()) for k in work}
        report["methods"][name] = dict(seeds=seeds, overall=metrics(*pooled), by_clock=by_clock, work=work)
    return report


def markdown(report):
    def pct(x):
        return f"{100*x:.2f}" if x is not None else "—"

    lines = [f"# Single-deletion replay on {report['cell']}", "",
             f"Four records per fixture across {report['fixtures']} fixtures, three frozen seeds and "
             f"zero-based decision times {', '.join(map(str, report['clocks']))}. "
             "FetchSlide uses the first four inventories of each fixture. LIBERO uses all four variants "
             "and averages failure over three late goals. These are descriptive counts with repeated fixtures.",
             "", "Each method follows its own greedy prefix. We force each legal deletion once and replay "
             "the same frozen policy greedily to the end. Future observations and outcomes are partially "
             "hidden at the decision. Realized losses on these records need not equal conditional expected "
             "costs or values under stochastic continuation. No evaluation outcome updates the policy.",
             "", "## Ranking", "",
             "A decision is nontrivial when terminal losses differ across branches. Best means the chosen "
             "branch attained the minimum, including ties. The two best columns condition on nontrivial "
             "decisions. Pair accuracy counts strict realized rankings only, with half credit for predicted "
             "ties. Relative MAE averages the absolute error of each unordered pair's cost difference "
             "over all decisions, including ties. A dash means no unequal branches.", "",
             "| Method | Clock | Nontrivial / total | Critic best % | Policy best % | Pair accuracy % | Relative MAE |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for name, item in report["methods"].items():
        for clock, s in [("All", item["overall"]), *item["by_clock"].items()]:
            lines.append(f"| {name} | {clock} | {s['nontrivial']} / {s['decisions']} | "
                         f"{pct(s['critic_best_nontrivial'])} | {pct(s['policy_best_nontrivial'])} | "
                         f"{pct(s['rank_accuracy'])} | {s['relative_mae']:.5f} |")
    lines += ["", "## All audited decisions", "",
              "Regret is realized loss above the best single fork at that prefix. The gap subtracts "
              "the loss of the minimum-score critic action from that of the deployed action. Positive "
              "values favor the critic for that one decision. Fitted Q deploys its critic. Counts show "
              "terminal memory requests and distinct evaluations after sharing within each fit.", "",
              "| Method | Choices agree % | Policy regret | Critic regret | Gap | Requests | Scored |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for name, item in report["methods"].items():
        s, w = item["overall"], item["work"]
        lines.append(f"| {name} | {pct(s['policy_critic_agreement'])} | {s['policy_regret']:.5f} | "
                     f"{s['critic_regret']:.5f} | {s['policy_minus_critic']:+.5f} | "
                     f"{w['requests']:,} | {w['scored_memories']:,} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("cell", choices=CELLS)
    parser.add_argument("names", nargs="+", choices=MODES)
    args = parser.parse_args()
    result = summarize(args.root, args.cell, args.names)
    body = markdown(result)
    for filename, txt in (("audit.json", json.dumps(result, allow_nan=False, indent=2)+"\n"),
                          ("audit.md", body)):
        tmp = args.root / (filename + ".tmp")
        tmp.write_text(txt)
        tmp.replace(args.root / filename)
    print(body, flush=True)


if __name__ == "__main__":
    main()
