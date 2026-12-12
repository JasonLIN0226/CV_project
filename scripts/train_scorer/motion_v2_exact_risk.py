"""Motion v2: train our deletion scorer on its exact expected loss and compare it with the attention policy.

    BM_MOTION_ROOT=<study folders> BM_SCRATCH=<scratch> python scripts/train_scorer/motion_v2_exact_risk.py \\
        --config configs/motion_v2/exact_risk.yaml --seed 0 --device cuda --out <dir> --checkpoints <dir>

Exploratory, development version 3 (methods/deletion_cost/motion_v2_exact.py). Needs the fresh scenes, features
and loss tables of scripts/prepare_data/motion_v2_fresh_shard.py. --seed is unused: every arm runs the three
scorer seeds of the config.

Fresh scene pairs: 0-511 fit and 512-607 dev, as in version 2; 608-703 is version 2's holdout, which has been
looked at once, scored here only to compare with version 2; 704-799 is this run's own check; 800-1823 are extra
fit scenes. Registered validation is not read.

Declared before the first run:
    arms      fit512 (the scenes version 2 trained on) and fit1536 (plus the extra fit scenes); nothing else differs
    primary   the LAST checkpoint of fit512 after the fixed number of epochs, scored on the check scenes
    secondary the dev-selected checkpoint (lowest dev loss over the epochs, step 0 included), and arm fit1536
    controls  attention (step 0), the cue pair [first visible frame after the kick, last frame before the
              ball is hidden] and the best pair after the fact (both read hidden fields), and a hand rule from
              observable salience alone (motion_v2_exact.salient_rule; threshold chosen on the fit scenes)

Before training the script checks, and stops if any fails: the batched greedy policy keeps the pairs version 2's
rollout keeps; the batched logits equal the single-state path; the exact soft risk equals plain recursion; and
the attention policy and the best pair reproduce version 2's dev and holdout numbers.

Writes <out>/exact_risk_seed0.json (every number), <out>/exact_risk_losses.npz (per-episode losses) and
<checkpoints>/<arm>_seed<seed>.pt (last and dev-selected weights with their input normalisation).

--arms and --seeds run part of the declared grid (one arm, or one scorer seed of it) in a job of its own, which
is how the run fits CPU time limits (about 4 s a step on 8 cores). Seeds and arms do not interact: each training
starts from torch.manual_seed(seed). scripts/aggregate_results/motion_v2_exact_risk.py puts the parts together
from the per-episode losses each job saves.

--preflight is a software and timing check, not a measurement: the same code on the scene pairs of two of the
six encode shards (preflight_pairs), one scorer seed, two epochs (--preflight-epochs), no comparison with
version 2. It reads no holdout or check scene (stand-ins for them come from the extra scenes) and writes
exact_risk_preflight_seed0.json; give it an --out and a --checkpoints folder of its own.

Development version 4 (configs/motion_v2/stats_risk.yaml; exploratory) is this script with two other arms. What
version 3 showed on its fit and dev scenes and its declared controls: the scorer fits the training scenes and
ties attention on new ones, while the hand rule reaches the cue pair everywhere; the scorer's learned part does
not read the salience the rule uses. Declared before the first run of version 4:
    arms      stats (the learned part reads only motion_v2_exact.pool_statistics: the pool's three saliences
              and two frame gaps) and frames_stats (version 3's frame residual plus the same term). Fit scenes
              0-511, seeds, epochs, batch, learning rate, weight decay, width and prior are version 3's.
    check2    scene pairs 1312-1823: no model of these arms has seen them and no policy has been scored on them.
              Scene pairs 800-1311 stay in reserve (the dry run takes its stand-ins from them).
    primary   the LAST checkpoint of stats against the attention policy on check2, paired by scene pair
    secondary stats against the hand rule on check2; frames_stats against attention on check2; the dev-selected
              checkpoints; holdout and check, which were read before, only to compare with version 3
    reading   stats and frames_stats both near the hand rule: the missing input was the cause. Only stats:
              capacity on frame features is. stats ties attention: the diagnosis is wrong.
    gate      the full run starts only if a dry run of stats on a third of the fit and dev scenes ends closer
              to the hand rule's dev loss than to attention's; otherwise the recipe is revised on fit and dev
              scenes and check2 stays unread
The script also checks the batched pool statistics and StatScorer against a single-state path before training.

--score-checkpoints <folder> trains nothing: it scores the saved last and dev-selected weights of --arms
(<folder>/<arm>_seed<seed>.pt, as a run of this script wrote them) on the config's scenes, with the same checks and
controls, and writes exact_risk_rescored_seed0.json and exact_risk_rescored_losses.npz. Used once, post hoc (8 Dec):
version 3's fit512 weights on check2, after both arms of version 4 had been scored there.
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from bounded_memory import runs  # noqa: E402
from bounded_memory.environments.motion_v2 import step34_core as core  # noqa: E402
from bounded_memory.evaluation.metrics import motion_v2 as metrics  # noqa: E402
from bounded_memory.methods.deletion_cost import motion_v2 as dc  # noqa: E402
from bounded_memory.methods.deletion_cost import motion_v2_exact as ex  # noqa: E402

SPLITS = ("fit", "dev", "holdout", "check", "check2")      # scored when the run has them
ARMS = {                                                   # name: (fit scenes, what the scorer's learned part reads)
    "fit512": ("fit", "frames"), "fit1536": ("fit+extra", "frames"),            # development version 3
    "stats": ("fit", "stats"), "frames_stats": ("fit", "frames+stats"),         # development version 4
}
PREFLIGHT_SHARDS, SHARDS = (0, 1), 6     # the encode shards (scene index % 6) a dry run reads


def scorer_factory(inputs, width):
    """make() for motion_v2_exact.train and load_state."""
    if inputs == "frames":
        return lambda: dc.ScorerV2(width)
    return lambda: ex.StatScorer(width, frames=inputs == "frames+stats")


def preflight_pairs(ranges, shards=PREFLIGHT_SHARDS, of=SHARDS):
    """Scene pairs of a dry run, {part: sorted indices}, all with index % of in shards. fit and dev come from their
    own ranges; the stand-ins for holdout, check and check2 (each as large as dev) and the rest of extra come from
    the extra scenes, so no holdout or check scene is read."""
    keep = lambda span: [i for i in span if i % of in shards]
    extra, n = keep(ranges["extra"]), len(keep(ranges["dev"]))
    stand_ins = [name for name in ("holdout", "check", "check2") if name in ranges]
    out = {"fit": keep(ranges["fit"]), "dev": keep(ranges["dev"]),
           **{name: extra[k * n:(k + 1) * n] for k, name in enumerate(stand_ins)}, "extra": extra[len(stand_ins) * n:]}
    return {name: out[name] for name in ranges}


def semantics(episodes, kept):
    """What the kept pairs are, in the evaluator's terms (hidden fields; never an input)."""
    rows = []
    for ep, (a, b) in zip(episodes, kept):
        m = ep["meta"]
        first, end = int(np.flatnonzero(m["sufficient"])[0]), int(m["end"])
        rows.append([b == end, a == first, a == first and b == end, bool(m["sufficient"][a] and m["sufficient"][b]), b - a])
    rows = np.asarray(rows, np.float64)
    return dict(zip(("keeps_last_cue_frame", "keeps_first_cue_frame", "is_cue_pair", "both_cue_frames",
                     "frames_apart"), rows.mean(0).tolist()))


def describe(losses, episodes, kept, baseline=None, rule=None):
    """Summary of one policy on one split; losses [E, 2] (+3, +6) or [seeds, E, 2]."""
    per_seed = None
    if losses.ndim == 3:
        per_seed = losses.mean((1, 2)).tolist()
        losses = losses.mean(0)
    out = {"+3": float(losses[:, 0].mean()), "+6": float(losses[:, 1].mean()), "mean": float(losses.mean())}
    if per_seed is not None:
        out["mean_per_seed"] = per_seed
    if kept is not None:
        out.update(semantics(episodes, kept))
    if baseline is not None:
        out["minus_attention"] = metrics.paired(losses, baseline, episodes)
    if rule is not None:
        out["minus_hand_rule"] = metrics.paired(losses, rule, episodes)
    return out


def reference_pairs(episodes, tables):
    """Kept pairs that read hidden fields or the future: the cue pair, the last two visible frames, the best pair."""
    cue, last, best = [], [], []
    for ep in episodes:
        m, q = ep["meta"], ep["rec"]["query"]
        cue.append(core.chosen_reference(ep, "b"))
        last.append(core.chosen_reference(ep, "last_visible"))
        mean = tables[ep["rec"]["id"]].mean(0)
        best.append(list(np.unravel_index(np.argmin(np.triu(mean, 1) + np.tril(np.full_like(mean, np.inf))), mean.shape)))
    return {"cue_pair": np.asarray(cue), "last_two_visible": np.asarray(last), "best_pair_after_the_fact": np.asarray(best)}


def software_checks(assets, episodes, tables, pk, device, log):
    """The batched code against version 2's single-state code on the dev episodes. Raises on a failure."""
    identity = dc.identity_norm()
    untrained = dc.ScorerV2().to(device)
    want = dc.rollout(assets, episodes, untrained, identity, device)
    got = ex.greedy(untrained, ex.tensor_norm(identity, device), pk).tolist()
    differ = sum(a != b for a, b in zip(want, got))
    torch.manual_seed(0)
    probe = dc.ScorerV2(64).to(device)
    with torch.no_grad():
        torch.nn.init.normal_(probe.head[-1].weight, std=0.5)
        probe.alpha.fill_(2.0)
    probe.eval()
    norm = ex.fit_normalization(pk)
    tnorm = ex.tensor_norm(norm, device)
    probe_differ = sum(a != b for a, b in zip(dc.rollout(assets, episodes, probe, norm, device),
                                              ex.greedy(probe, tnorm, pk).tolist()))
    rng, worst = np.random.default_rng(0), 0.0
    for e in rng.choice(len(episodes), min(40, len(episodes)), replace=False):
        ep = episodes[e]
        a = int(rng.integers(2, ep["rec"]["query"] - 3))
        i, j = sorted(rng.choice(a, 2, replace=False).tolist())
        x, c, prior = dc.observe(assets, ep, a + 4, (i, j, a))
        x, c = dc.normalize(norm, x[None], c[None])
        with torch.inference_mode():
            single = probe(torch.as_tensor(x, device=device), torch.as_tensor(c, device=device),
                           torch.as_tensor(prior[None], device=device))[0]
            batched, _ = ex.stage_logits(probe, tnorm, pk, torch.tensor([int(e)], device=device), a)
        worst = max(worst, float((batched[0, pk.pos[a][i, j]] - single).abs().max()))
    soft = ex.mean_risk(probe, tnorm, pk)
    recursion = []
    for e in np.argsort([ep["rec"]["query"] for ep in episodes], kind="stable")[:3]:
        exact = ex.brute_force(assets, episodes[e], tables[episodes[e]["rec"]["id"]], probe, norm, device)
        recursion.append(abs(float(soft[e]) - exact) / exact)
    hard = ex.mean_risk(probe, tnorm, pk, hard=True)
    looked_up = metrics.final_pair_losses(tables, episodes, ex.greedy(probe, tnorm, pk)).mean(1)
    record = {"episodes": len(episodes), "untrained_pairs_differing_from_v2_rollout": differ,
              "probe_pairs_differing_from_v2_rollout": probe_differ, "largest_logit_difference": worst,
              "soft_risk_relative_error_vs_recursion": recursion,
              "greedy_risk_largest_relative_error_vs_table": float(np.max(np.abs(hard - looked_up) / looked_up))}
    log(f"software checks: {record}")
    if (max(differ, probe_differ) > max(1, len(episodes) // 100) or worst > 1e-3 or max(recursion) > 1e-3
            or record["greedy_risk_largest_relative_error_vs_table"] > 1e-4):
        raise SystemExit(f"batched exact-risk code disagrees with version 2's single-state code: {record}")
    return record


def stat_checks(assets, episodes, tables, pk, attention, device, log):
    """StatScorer's batched code against its single-state path on the dev episodes. Raises on a failure.

    attention: the attention policy's kept pairs on these episodes. Both kinds of scorer are checked."""
    norm = ex.fit_normalization(pk, stats=True)
    tnorm = ex.tensor_norm(norm, device)
    record = {"episodes": len(episodes)}
    for frames in (False, True):
        name = "frames_stats" if frames else "stats"
        untrained = ex.StatScorer(64, frames=frames).to(device).eval()
        not_attention = int((ex.greedy(untrained, tnorm, pk) != attention).any(1).sum())
        torch.manual_seed(1)
        probe = ex.StatScorer(64, frames=frames).to(device)
        with torch.no_grad():
            torch.nn.init.normal_(probe.stats[-1].weight, std=0.5)
            if frames:
                torch.nn.init.normal_(probe.head[-1].weight, std=0.5)
            probe.alpha.fill_(2.0)
        probe.eval()
        some = [int(e) for e in np.random.default_rng(1).choice(len(episodes), min(24, len(episodes)), replace=False)]
        want = ex.reference_rollout(assets, [episodes[e] for e in some], probe, norm, device)
        got = ex.greedy(probe, tnorm, pk)[some].tolist()
        differ = sum(a != b for a, b in zip(want, got))
        rng, worst = np.random.default_rng(2), 0.0
        for e in rng.choice(len(episodes), min(40, len(episodes)), replace=False):
            ep = episodes[e]
            a = int(rng.integers(2, ep["rec"]["query"] - 3))
            i, j = sorted(rng.choice(a, 2, replace=False).tolist())
            single = ex.single_state_logits(assets, ep, a + 4, (i, j, a), probe, norm, device)
            with torch.inference_mode():
                rows = torch.tensor([int(e)], device=device)
                full, _ = ex.stage_logits(probe, tnorm, pk, rows, a)
                one, _ = ex.stage_logits(probe, tnorm, pk, rows, a, torch.tensor([[i]], device=device),
                                         torch.tensor([[j]], device=device))
            worst = max(worst, float((full[0, pk.pos[a][i, j]] - single).abs().max()), float((one[0, 0] - single).abs().max()))
        soft, recursion = ex.mean_risk(probe, tnorm, pk), []
        for e in np.argsort([ep["rec"]["query"] for ep in episodes], kind="stable")[:3]:
            exact = ex.brute_force(assets, episodes[e], tables[episodes[e]["rec"]["id"]], probe, norm, device)
            recursion.append(abs(float(soft[e]) - exact) / exact)
        record[name] = {"untrained_pairs_differing_from_attention": not_attention,
                        "probe_pairs_differing_from_single_state_replay": differ, "replayed_episodes": len(some),
                        "largest_logit_difference": worst, "soft_risk_relative_error_vs_recursion": recursion}
        if not_attention or differ > 1 or worst > 1e-3 or max(recursion) > 1e-3:
            raise SystemExit(f"the statistics scorer's batched code disagrees with its single-state path: {record}")
    log(f"statistics scorer checks: {record}")
    return record


def reproduction(references, expected, log, tolerance=0.05):
    """Version 2's published dev and holdout numbers, which the same scenes and readers must give again."""
    got = {"attention_dev": references["dev"]["attention"]["mean"],
           "attention_holdout": references["holdout"]["attention"]["mean"],
           "best_pair_dev": references["dev"]["best_pair_after_the_fact"]["mean"],
           "best_pair_holdout": references["holdout"]["best_pair_after_the_fact"]["mean"]}
    record = {k: {"version2": float(expected[k]), "here": got[k], "relative_difference": got[k] / float(expected[k]) - 1}
              for k in got}
    log(f"reproduction of version 2: {record}")
    if any(abs(v["relative_difference"]) > tolerance for v in record.values()):
        raise SystemExit(f"version 2's numbers are not reproduced within {tolerance:.0%}: {record}")
    return record


def load_saved(path, arm, seed, width, inputs):
    """What motion_v2_exact.train returned for the weights run() saved at `path`, without the history."""
    saved = torch.load(path, map_location="cpu", weights_only=False)        # numpy normalisation: not weights only
    found = (saved["arm"], int(saved["seed"]), int(saved["width"]), saved.get("inputs", "frames"))
    if found != (arm, seed, width, inputs):
        raise SystemExit(f"{path} holds {found}, not {(arm, seed, width, inputs)}")
    return saved["norm"], saved["last"], {"state": saved["dev_selected"], "epoch": int(saved["dev_selected_epoch"])}, []


def run(assets, parts, tables, cfg, device, checkpoints, log, expected=None, saved=None):
    """Everything after loading. parts: {fit, dev, holdout, check[, check2][, extra]: episodes}. Returns (summary, arrays).
    saved: a folder of weights an earlier run wrote; they are scored and nothing is trained or saved."""
    splits = [name for name in SPLITS if name in parts]
    arms = list(cfg.get("arms", ["fit512", "fit1536"]))
    packs = {name: ex.pack(assets, parts[name], tables, device) for name in splits}
    identity = ex.tensor_norm(dc.identity_norm(), device)
    arrays, summary = {}, {"splits": {k: {"episodes": len(v), "scene_pairs": len({e["rec"]["pair"] for e in v})}
                                      for k, v in parts.items()}}
    summary["software_checks"] = software_checks(assets, parts["dev"], tables, packs["dev"], device, log)

    def losses(split, kept):
        return metrics.final_pair_losses(tables, parts[split], kept)

    # controls
    attention = {s: ex.greedy(ex.prior_model(1.0, 8, device), identity, packs[s]) for s in splits}
    base = {s: losses(s, attention[s]) for s in splits}
    references = {s: {"attention": describe(base[s], parts[s], attention[s])} for s in splits}
    for s in splits:
        arrays[f"attention/{s}"] = base[s]
        arrays[f"episode/{s}"] = np.array([ep["rec"]["id"] for ep in parts[s]])
        arrays[f"pair/{s}"] = np.array([ep["rec"]["pair"] for ep in parts[s]])
        for name, kept in reference_pairs(parts[s], tables).items():
            arrays[f"{name}/{s}"] = losses(s, kept)
            references[s][name] = describe(arrays[f"{name}/{s}"], parts[s], kept, base[s])
    if expected is not None:
        summary["reproduction"] = reproduction(references, expected, log)
    thresholds = [float(t) for t in cfg["rule_thresholds"]]
    rule_fit = {t: float(losses("fit", ex.greedy(ex.prior_model(1.0, 8, device), identity, packs["fit"],
                                                  rule=ex.salient_rule(t))).mean()) for t in thresholds}
    chosen = min(thresholds, key=lambda t: (rule_fit[t], t))
    summary["salient_rule"] = {"threshold": chosen, "fit_mean_by_threshold": {str(t): v for t, v in rule_fit.items()}}
    for s in splits:
        kept = ex.greedy(ex.prior_model(1.0, 8, device), identity, packs[s], rule=ex.salient_rule(chosen))
        arrays[f"salient_rule/{s}"] = losses(s, kept)
        references[s]["salient_rule"] = describe(arrays[f"salient_rule/{s}"], parts[s], kept, base[s])
    summary["controls"] = references
    for s in ("dev", "check"):
        log(f"controls {s}: " + ", ".join(f"{k} {v['mean']:.6f}" for k, v in references[s].items()))
    if any(ARMS[arm][1] != "frames" for arm in arms):
        summary["stat_checks"] = stat_checks(assets, parts["dev"], tables, packs["dev"], attention["dev"], device, log)

    # the scorer
    alpha, calibration = ex.calibrate_alpha(packs["fit"], device, tuple(cfg["alpha_grid"]), float(cfg["alpha_tolerance"]))
    summary["calibration"] = {"alpha": alpha, **calibration}
    log(f"prior sharpness {alpha}: {calibration}")
    scale = calibration["greedy_attention"]
    dev_loss = lambda kept: losses("dev", kept).mean()
    seeds, width = [int(s) for s in cfg["seeds"]], int(cfg["width"])
    summary["arms"] = {}
    for arm in arms:
        scenes, inputs = ARMS[arm]
        fit = parts["fit"] + (parts.get("extra", []) if scenes == "fit+extra" else [])
        pk_fit = packs["fit"] if scenes == "fit" else ex.pack(assets, fit, tables, device)
        make = scorer_factory(inputs, width)
        record = {"fit_episodes": len(fit), "inputs": inputs, "histories": {}, "selected_epochs": {}}
        scored = {which: {s: [] for s in splits} for which in ("last", "dev_selected")}
        kept_last = {s: None for s in splits}
        for seed in seeds:
            if saved is not None:
                norm, final, best, history = load_saved(Path(saved) / f"{arm}_seed{seed}.pt", arm, seed, width, inputs)
                log(f"arm {arm} seed {seed}: scoring {Path(saved) / f'{arm}_seed{seed}.pt'} (dev-selected epoch {best['epoch']})")
            else:
                log(f"arm {arm} seed {seed}: {len(fit)} fit episodes, learned part reads {inputs}")
                norm, final, best, history = ex.train(
                    pk_fit, packs["dev"], dev_loss, seed, device, alpha, scale, epochs=int(cfg["epochs"]),
                    batch=int(cfg["batch_episodes"]), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]),
                    width=width, log=lambda m: log(f"  [{arm} {seed}] {m}"), make=make)
            record["histories"][str(seed)] = history
            record["selected_epochs"][str(seed)] = best["epoch"]
            if checkpoints is not None and saved is None:
                Path(checkpoints).mkdir(parents=True, exist_ok=True)
                torch.save({"arm": arm, "seed": seed, "width": width, "inputs": inputs, "alpha0": alpha, "norm": norm, "last": final,
                            "dev_selected": best["state"], "dev_selected_epoch": best["epoch"]},
                           Path(checkpoints) / f"{arm}_seed{seed}.pt")
            tnorm = ex.tensor_norm(norm, device)
            for which, state in (("last", final), ("dev_selected", best["state"])):
                model = ex.load_state(state, width, device, make)
                for s in splits:
                    kept = ex.greedy(model, tnorm, packs[s])
                    scored[which][s].append(losses(s, kept))
                    if which == "last" and seed == seeds[0]:
                        kept_last[s] = kept
        for which in scored:
            record[which] = {}
            for s in splits:
                stack = np.stack(scored[which][s])                       # [seeds, E, 2]
                arrays[f"{arm}/{which}/{s}"] = stack
                record[which][s] = describe(stack, parts[s], kept_last[s] if which == "last" else None, base[s],
                                            arrays[f"salient_rule/{s}"])
            log(f"arm {arm} {which}: " + ", ".join(
                f"{s} {record[which][s]['mean']:.6f} ({record[which][s]['minus_attention']['difference']:+.6f})" for s in splits))
        summary["arms"][arm] = record
    return summary, arrays


def main():
    ap = runs.parser(__doc__)
    ap.add_argument("--checkpoints", type=Path, required=True)
    ap.add_argument("--arms", default=None, help="comma-separated (default: the config's arms, else fit512,fit1536)")
    ap.add_argument("--seeds", default=None, help="scorer seeds of this job, comma-separated (default: all of the config's)")
    ap.add_argument("--preflight", action="store_true",
                    help="software and timing check on two of the six encode shards; reads no holdout or check scene")
    ap.add_argument("--preflight-epochs", type=int, default=2)
    ap.add_argument("--score-checkpoints", type=Path, default=None,
                    help="score the weights an earlier run saved in this folder instead of training; --checkpoints is unused")
    args = ap.parse_args()
    if args.preflight and args.score_checkpoints:
        raise SystemExit("--score-checkpoints scores saved weights; a dry run trains its own")
    os.environ.setdefault("BM_REPO", str(runs.REPO))
    task = runs.Task(args, "exact_risk_preflight" if args.preflight else
                     "exact_risk_rescored" if args.score_checkpoints else "exact_risk")
    if task.done():
        return
    from bounded_memory.environments.motion_v2 import fresh, frozen
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    config = runs.load_config(args.config)
    cfg = dict(config["exact_risk"])
    cfg["arms"] = args.arms.split(",") if args.arms else list(cfg.get("arms", ["fit512", "fit1536"]))
    if not set(cfg["arms"]) <= set(ARMS):
        raise SystemExit(f"--arms {cfg['arms']} are not all among {sorted(ARMS)}")
    if args.seeds:
        wanted = [int(s) for s in args.seeds.split(",")]
        if not set(wanted) <= set(cfg["seeds"]):
            raise SystemExit(f"--seeds {wanted} are not all among the declared seeds {cfg['seeds']}")
        cfg["seeds"] = wanted
    paths = frozen.Paths.from_config(config["assets"])
    task.info["verification"] = {k: v.get("checked", v.get("ok")) for k, v in frozen.verify(paths, ["ordinary"]).items()}
    assets = frozen.load(paths, args.device)
    root, folder = config["fresh"]["root"], Path(config["fresh"]["tables"])
    ranges = dict(fresh.ranges(config["fresh"]))
    ranges["check"] = range(ranges["holdout"].stop, ranges["holdout"].stop + int(cfg["check_pairs"]))
    ranges["extra"] = range(ranges["check"].stop, ranges["check"].stop + int(cfg["extra_fit_pairs"]))
    if "check2" in cfg:
        ranges["check2"] = range(int(cfg["check2"][0]), int(cfg["check2"][1]))
    written = {k: [v.start, v.stop] for k, v in ranges.items()}
    if args.preflight:
        ranges = preflight_pairs(ranges)
        written = {k: {"scene_pairs": len(v), **({"first": v[0], "last": v[-1]} if v else {})} for k, v in ranges.items()}
        cfg.update(seeds=cfg["seeds"][:1], epochs=args.preflight_epochs, version2=None)
        task.info["preflight"] = (f"dry run on scene pairs with index % {SHARDS} in {list(PREFLIGHT_SHARDS)}; the parts "
                                  "called holdout and check are extra fit scenes; not a measurement")
    if not any(ARMS[arm][0] == "fit+extra" for arm in cfg["arms"]):
        ranges.pop("extra")
        written.pop("extra")
    chosen = [i for span in ranges.values() for i in span]
    if len(chosen) != len(set(chosen)):
        raise SystemExit(f"the scene-pair ranges of this run overlap: {written}")
    records = [r for r in fresh.records(root) if any(r["scene_index"] in span for span in ranges.values())]
    unfinished = [r["id"] for r in records
                  if not (Path(root) / "features" / "episodes" / f"{r['id']}.npz").exists()
                  or not (folder / f"{r['id']}.npy").exists()]
    if unfinished or len(records) != 2 * sum(len(span) for span in ranges.values()):
        raise SystemExit(f"{len(unfinished)} of {len(records)} episodes lack features or a loss table "
                         "(scripts/prepare_data/motion_v2_fresh_shard.py)")
    if not args.preflight:                                               # a dry run leaves the shared index alone
        fresh.encode(assets, root, records, args.device, log=task.log)   # all cached: rewrites the complete index
    parts = {name: [] for name in ranges}
    for i, rec in enumerate(records):
        ep = fresh.episode(assets, root, rec)
        ep.pop("z")                                                      # 5120-d features: only the tables needed them
        parts[next(name for name, span in ranges.items() if rec["scene_index"] in span)].append(ep)
        if i % 500 == 0:
            task.log(f"episodes {i + 1}/{len(records)}")
    tables = dc.load_tables(folder, [ep for part in parts.values() for ep in part])
    if args.score_checkpoints:
        task.info["rescored"] = f"weights of {args.score_checkpoints}; nothing is trained"
    summary, arrays = run(assets, parts, tables, cfg, args.device, args.checkpoints, task.log, cfg.get("version2"),
                          args.score_checkpoints)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(Path(args.out) / f"{task.name}_losses.npz", **{k.replace("/", "__"): v for k, v in arrays.items()})
    task.write(environment="motion_v2", config_block=cfg, ranges=written, tables=str(folder), **summary)


if __name__ == "__main__":
    main()
