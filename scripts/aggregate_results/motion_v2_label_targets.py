"""Exploratory, post hoc: can the selector's inputs predict the cheaper deletion on Motion v2?

Uses only the archived step-3/4 label packs (job 17925): selector inputs, per-deletion costs
(forced deletion, then attention continuation to the query; position MSE, mean of 3 readers and
+3/+6). Nothing here touches features, readers, RGB, or any confirmation/test data.

A. Cross-fit by scene pair inside the validation labels (out-of-sample for the frozen readers).
B. Train on the train labels (in-sample for the readers), test on validation labels (the registered setting).
A2. Cross-fit inside the train labels.
C. Identical-input sibling pairs: averaged soft-label target (what KD learns) vs lowest mean cost.

Same registered `set` student (width 60), Adam 1e-3, batch 128, 1000 steps; only the target changes.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

torch.set_num_threads(4)
G = Path(sys.argv[1])
OUT = Path(sys.argv[2])
COST = sys.argv[3] if len(sys.argv) > 3 else "use_time_position"
KINDS = ("ce_rms", "ce_state", "ce_cold", "ce_warm", "ce_hard", "reg")
STEPS, BATCH, EVAL_AT, SEEDS = 1000, 128, (0, 100, 300, 1000), (17, 29, 43)


def load(split):
    d = G / "labels" / split
    with np.load(d / "inputs.npz") as z:
        items, context = z["items"], z["context"]
    with np.load(d / "labels.npz") as z:
        cost = z[COST]
    states = json.loads((d / "states.json").read_text())["records"]
    return dict(items=items, context=context, cost=cost, states=states,
                pair=np.array([s["pair_id"] for s in states]),
                episode=np.array([s["episode_id"] for s in states]),
                clock=np.array([s["clock"] for s in states]),
                behavior=np.array([s["behavior"] for s in states]))


class Scorer(nn.Module):
    """The registered `set` student (step34_students.TerminalScorer, width 60). Output: deletion logits."""

    def __init__(self, width=60):
        super().__init__()
        self.phi = nn.Sequential(nn.Linear(783, width), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(2 * width, width), nn.ReLU(), nn.Linear(width, 1))

    def forward(self, items, context):
        h = self.phi(torch.cat((items, context[:, None].expand(-1, 3, -1)), -1))
        h = torch.cat((h, h.mean(1, keepdim=True).expand(-1, 3, -1)), -1)
        return self.head(h).squeeze(-1)


def softmax(logits):
    logits = logits - logits.max(1, keepdims=True)
    e = np.exp(logits)
    return e / e.sum(1, keepdims=True)


def make_target(cost, kind, rms):
    c = cost - cost.mean(1, keepdims=True)
    if kind == "reg":            # centred raw cost (delete-logit scale): conditional-mean target
        return -c / rms
    if kind == "ce_rms":         # registered Motion target: softmax(-(cost - mean) / train RMS)
        return softmax(-c / rms)
    if kind == "ce_cold":
        return softmax(-c / (0.2 * rms))
    if kind == "ce_warm":
        return softmax(-c / (5.0 * rms))
    if kind == "ce_state":       # Gate/PushT-style: each state's costs divided by their own std
        return softmax(-cost / np.maximum(cost.std(1, keepdims=True), 1e-6))
    if kind == "ce_hard":        # one-hot on the cheapest deletion, ties shared
        m = (cost == cost.min(1, keepdims=True)).astype(np.float64)
        return m / m.sum(1, keepdims=True)
    raise ValueError(kind)


def fit(train, test, kind, seed):
    flat = train["items"].reshape(-1, 259)
    im, isd = flat.mean(0), np.maximum(flat.std(0), 1e-4)
    cm, csd = train["context"].mean(0), np.maximum(train["context"].std(0), 1e-4)
    t = lambda a: torch.as_tensor(a, dtype=torch.float32)
    xi, xc = t((train["items"] - im) / isd), t((train["context"] - cm) / csd)
    yi, yc = t((test["items"] - im) / isd), t((test["context"] - cm) / csd)
    c = train["cost"] - train["cost"].mean(1, keepdims=True)
    rms = max(float(np.sqrt(np.mean(c ** 2))), 1e-8)
    y = t(make_target(train["cost"], kind, rms))
    torch.manual_seed(seed)
    model = Scorer()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    rng = np.random.default_rng(seed)
    out = {}
    for step in range(STEPS + 1):
        if step in EVAL_AT:
            model.eval()
            with torch.inference_mode():
                out[step] = model(yi, yc).numpy().copy()
            model.train()
        if step == STEPS:
            break
        idx = torch.as_tensor(rng.integers(0, len(xi), BATCH))
        logits = model(xi[idx], xc[idx])
        if kind == "reg":
            loss = ((logits - logits.mean(1, keepdim=True)) - y[idx]).pow(2).mean()
        else:
            loss = -(y[idx] * torch.log_softmax(logits, -1)).sum(-1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    return out


def subset(data, mask):
    return {k: (v[mask] if isinstance(v, np.ndarray) else [s for s, m in zip(v, mask) if m]) for k, v in data.items()}


def crossfit(data, folds=8, seed=0):
    """Out-of-fold deletion logits [kind][step] -> [seeds, N, 3], folds made of whole scene pairs."""
    pairs = np.array(sorted(set(data["pair"])))
    order = np.random.default_rng(seed).permutation(len(pairs))
    fold_of = {p: i % folds for i, p in zip(range(len(pairs)), pairs[order])}
    fold = np.array([fold_of[p] for p in data["pair"]])
    logits = {k: {s: np.zeros((len(SEEDS), len(fold), 3)) for s in EVAL_AT} for k in KINDS}
    for f in range(folds):
        tr, te = subset(data, fold != f), subset(data, fold == f)
        for kind in KINDS:
            for si, sd in enumerate(SEEDS):
                res = fit(tr, te, kind, sd)
                for s in EVAL_AT:
                    logits[kind][s][si, fold == f] = res[s]
        print(f"  fold {f + 1}/{folds} done", flush=True)
    return logits


def transfer(train, test):
    logits = {k: {s: np.zeros((len(SEEDS), len(test["cost"]), 3)) for s in EVAL_AT} for k in KINDS}
    for kind in KINDS:
        for si, sd in enumerate(SEEDS):
            res = fit(train, test, kind, sd)
            for s in EVAL_AT:
                logits[kind][s][si] = res[s]
    return logits


def boot(per_pair, n=5000, seed=1):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(per_pair), (n, len(per_pair)))
    means = per_pair[idx].mean(1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def report(data, logits, title):
    cost, pair = data["cost"], data["pair"]
    uniform, oracle = cost.mean(1), cost.min(1)
    informative = np.ptp(cost, 1) > 0
    pairs = np.array(sorted(set(pair)))
    pidx = {p: np.flatnonzero(pair == p) for p in pairs}

    def pair_mean(v):
        return np.array([v[pidx[p]].mean() for p in pairs])

    out = {"states": int(len(cost)), "informative_share": float(informative.mean()),
           "uniform": float(uniform.mean()), "oracle_per_state": float(oracle.mean()),
           "delete_oldest": float(cost[:, 0].mean()), "delete_middle": float(cost[:, 1].mean()),
           "delete_newest": float(cost[:, 2].mean()), "students": {}}
    gap = uniform.mean() - oracle.mean()
    print(f"\n== {title}: {len(cost)} states, {100 * informative.mean():.1f}% informative")
    print(f"   uniform {uniform.mean():.6f}  per-state oracle {oracle.mean():.6f}  "
          f"delete oldest/middle/newest {cost[:, 0].mean():.6f}/{cost[:, 1].mean():.6f}/{cost[:, 2].mean():.6f}")
    print(f"   {'target':9s} {'step':>5s} {'cost':>9s} {'norm.regret':>11s} {'minus uniform [95% CI over scene pairs]':>42s} {'top1(inf)':>9s}")
    for kind in KINDS:
        out["students"][kind] = {}
        for s in EVAL_AT:
            chosen = logits[kind][s].argmax(-1)                       # [seeds, N]
            realized = np.take_along_axis(cost[None].repeat(len(SEEDS), 0), chosen[..., None], -1)[..., 0].mean(0)
            diff = pair_mean(realized - uniform)
            hit = (np.take_along_axis(cost[None].repeat(len(SEEDS), 0), chosen[..., None], -1)[..., 0]
                   <= oracle[None] + 1e-15)[:, informative].mean()
            entry = {"cost": float(realized.mean()), "normalized_regret": float((realized.mean() - oracle.mean()) / gap),
                     "minus_uniform": float(diff.mean()), "ci95": boot(diff), "top1_informative": float(hit)}
            out["students"][kind][s] = entry
            print(f"   {kind:9s} {s:5d} {entry['cost']:9.6f} {entry['normalized_regret']:11.3f} "
                  f"{entry['minus_uniform']:+12.6f} [{entry['ci95'][0]:+.6f}, {entry['ci95'][1]:+.6f}] {hit:9.3f}")
    # regression against the registered soft target, paired
    for s in (300, 1000):
        a = np.take_along_axis(cost[None].repeat(len(SEEDS), 0), logits["reg"][s].argmax(-1)[..., None], -1)[..., 0].mean(0)
        b = np.take_along_axis(cost[None].repeat(len(SEEDS), 0), logits["ce_rms"][s].argmax(-1)[..., None], -1)[..., 0].mean(0)
        d = pair_mean(a - b)
        out[f"reg_minus_ce_rms_step{s}"] = {"difference": float(d.mean()), "ci95": boot(d)}
        print(f"   reg minus ce_rms at step {s}: {d.mean():+.6f} [{boot(d)[0]:+.6f}, {boot(d)[1]:+.6f}]")
    return out


def siblings(data, rms):
    """Identical-input sibling pairs: what the averaged soft label prefers vs the lowest mean cost."""
    groups = {}
    for i, s in enumerate(data["states"]):
        groups.setdefault((s["pair_id"], s["behavior"], s["clock"]), []).append(i)
    same = [(a, b) for a, b in groups.values()
            if np.array_equal(data["items"][a], data["items"][b]) and np.array_equal(data["context"][a], data["context"][b])]
    idx = np.asarray(same)
    c = data["cost"][idx]                                             # [pairs, 2 siblings, 3 deletions]
    mean_cost = c.mean(1)
    informative = (np.ptp(c, -1) > 0).any(1)
    out = {"identical_input_pairs": int(len(idx)), "informative": int(informative.sum()),
           "per_sibling_best": float(c.min(-1).mean()), "best_shared": float(mean_cost.min(-1).mean()),
           "uniform": float(mean_cost.mean()), "rules": {}}
    print(f"\n== C. identical-input sibling pairs: {len(idx)} ({informative.sum()} informative)")
    print(f"   per-sibling hindsight best {out['per_sibling_best']:.6f}  best shared deletion {out['best_shared']:.6f}  uniform {out['uniform']:.6f}")
    best = mean_cost.min(-1)
    for name, tau in (("tau=0.2rms", 0.2 * rms), ("tau=rms (registered)", rms), ("tau=5rms", 5 * rms), ("tau=25rms", 25 * rms)):
        q = np.stack([softmax(-(c[:, k] - c[:, k].mean(-1, keepdims=True)) / tau) for k in range(2)], 1).mean(1)
        pick = q.argmax(-1)                                           # deletion the averaged soft label ranks first
        got = mean_cost[np.arange(len(idx)), pick]
        wrong = (got > best + 1e-15)
        out["rules"][name] = {"cost": float(got.mean()), "excess_over_best_shared": float((got - best).mean()),
                              "picks_costlier_share_of_informative": float(wrong[informative].mean())}
        print(f"   averaged soft label, {name:22s}: cost {got.mean():.6f}  excess {np.mean(got - best):.6f}  "
              f"picks a costlier deletion in {100 * wrong[informative].mean():.1f}% of informative pairs")
    q = np.stack([softmax(-c[:, k] / np.maximum(c[:, k].std(-1, keepdims=True), 1e-6)) for k in range(2)], 1).mean(1)
    got = mean_cost[np.arange(len(idx)), q.argmax(-1)]
    out["rules"]["per-state std (Gate-style)"] = {"cost": float(got.mean()), "excess_over_best_shared": float((got - best).mean()),
                                                  "picks_costlier_share_of_informative": float((got > best + 1e-15)[informative].mean())}
    print(f"   averaged soft label, per-state std (Gate)  : cost {got.mean():.6f}  excess {np.mean(got - best):.6f}  "
          f"picks a costlier deletion in {100 * (got > best + 1e-15)[informative].mean():.1f}% of informative pairs")
    # how saturated are the registered soft labels?
    z = np.abs(data["cost"] - data["cost"].mean(1, keepdims=True)) / rms
    out["label_scale"] = {"rms": rms, "share_states_max_abs_centered_cost_over_2rms": float((z.max(1) > 2).mean()),
                          "share_states_over_5rms": float((z.max(1) > 5).mean()),
                          "centered_cost_kurtosis": float(np.mean(z ** 4) / np.mean(z ** 2) ** 2)}
    print(f"   label scale: rms {rms:.6f}; states with |centred cost| > 2 rms {100 * out['label_scale']['share_states_max_abs_centered_cost_over_2rms']:.1f}%, "
          f"> 5 rms {100 * out['label_scale']['share_states_over_5rms']:.1f}%; kurtosis {out['label_scale']['centered_cost_kurtosis']:.1f}")
    return out


def main():
    train, val = load("train"), load("validation")
    c = train["cost"] - train["cost"].mean(1, keepdims=True)
    rms = float(np.sqrt(np.mean(c ** 2)))
    result = {"cost_label": COST, "train_rms": rms}
    result["C_siblings_validation"] = siblings(val, rms)
    print("\nA. cross-fit inside validation labels (8 folds of whole scene pairs)", flush=True)
    result["A_crossfit_validation"] = report(val, crossfit(val), "A. validation labels, out-of-fold")
    print("\nB. train labels -> validation labels", flush=True)
    result["B_train_to_validation"] = report(val, transfer(train, val), "B. trained on train labels, tested on validation labels")
    print("\nA2. cross-fit inside train labels (8 folds of whole scene pairs)", flush=True)
    result["A2_crossfit_train"] = report(train, crossfit(train), "A2. train labels, out-of-fold")
    OUT.write_text(json.dumps(result, indent=2))
    print("\nwrote", OUT)


if __name__ == "__main__":
    main()
