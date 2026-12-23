"""Train portable selectors or reproduce bundled comparisons."""
import argparse
from importlib import import_module
import json
from pathlib import Path

import numpy as np

from .training import fit_networks, fit_values


def _seeds(config, single):
    if single is not None and single not in config["seeds"]:
        raise ValueError("Requested seed is absent from the config")
    return [single] if single is not None else config["seeds"]


def refit(args, config):
    from .environments import refit

    if args.method == "actor-critic":
        result = {}
        for seed in _seeds(config, args.seed):
            result.update(refit.actor_critic(args.root, config, seed, replay=args.command == "replay"))
    elif args.method == "values":
        result = refit.values(args.root, config)
    else:
        result = {}
        for seed in _seeds(config, args.seed):
            result.update(refit.networks(args.root, config, seed))
    changed = [k for k, r in result.items() if r["changed_memories"] or r["changed_commands"]]
    return {"result": result, "changed": changed, "checked": sum(r["count"] for r in result.values())}


def train(args, config):
    from .environments.arrays import PairData

    train_data = PairData.load(args.train)
    test_data = PairData.load(args.evaluate) if args.evaluate else None
    args.save.mkdir(parents=True, exist_ok=False)
    (args.save / "config.json").write_text(json.dumps(config, indent=2))
    results = {}

    def save(name, params, selected):
        if Path(name).name != name:
            raise ValueError("Use simple policy names")
        with (args.save / f"{name}.npz").open("xb") as stream:
            np.savez_compressed(stream, **params)
        scores = test_data.measure(selected) if test_data is not None else {}
        results[name] = {key: float(v.mean()) for key, v in scores.items()}

    if args.method == "actor-critic":
        import torch
        from .environments import actor

        torch.set_num_threads(1)
        streams = actor.pair_stream(train_data, config["budget"])
        test = actor.ArrayStream(test_data.features, streams.budget) if test_data else None
        for seed in _seeds(config, args.seed):
            run = actor.train(streams, config, seed)
            ids = run.actor.select(test, test.rows).numpy() if test else None
            params = {key: t.numpy() for key, t in run.actor.state_dict().items()}
            name = f"actor-critic_{seed}"
            save(name, params, ids)
            results[name].update(decisions=run.decisions, requests=run.requests, forecasts=run.forecasts)
    elif args.method == "values":
        for name, policy in fit_values(train_data, config):
            ids = policy.select(test_data.symbols) if test_data else None
            save(name, {"values": policy.values}, ids)
    else:
        from .methods import neural

        for seed in _seeds(config, args.seed):
            for arm, run in fit_networks(train_data, config, seed):
                ids = neural.greedy(run.policy, test_data.features).numpy() if test_data else None
                params = {key: t.detach().cpu().numpy() for key, t in run.policy.state_dict().items()}
                save(f"{arm}_{seed}", params, ids)
    return results


def main():
    parser = argparse.ArgumentParser(prog="retention", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    verify = commands.add_parser("verify", help="Recompute archived comparisons")
    suites = ("motion", "pusht", "fetch", "legacy")
    verify.add_argument("suite", choices=(*suites, "paper", "all"), nargs="?", default="all")
    verify.add_argument("--root", type=Path, default=Path("evidence"))
    check = commands.add_parser("refit", help="Retrain and compare every held-out choice")
    check.add_argument("--root", type=Path, default=Path("evidence/fetch"))
    replay = commands.add_parser("replay", help="Run archived actors on all held-out FetchSlide inputs")
    replay.add_argument("--root", type=Path, default=Path("evidence/fetch"))
    replay.add_argument("method", choices=("actor-critic",))
    replay.add_argument("--seed", type=int)
    replay.add_argument("--config", type=Path)
    fit = commands.add_parser("train", help="Fit policies on custom NPZ streams")
    fit.add_argument("--train", type=Path, required=True)
    fit.add_argument("--evaluate", type=Path)
    fit.add_argument("--save", type=Path, required=True)
    for cmd in (check, fit):
        cmd.add_argument("method", choices=("values", "neural", "actor-critic"))
        cmd.add_argument("--config", type=Path)
        cmd.add_argument("--seed", type=int, help="Choose a training seed")
    args = parser.parse_args()
    if args.command == "verify":
        report = {name: import_module(f".environments.{name}", package="retention").verify(args.root / name)
                  for name in (suites if args.suite == "all" else (args.suite,))}
    else:
        if args.seed is not None and args.method == "values":
            parser.error("--seed applies to neural and actor-critic fits")
        path = args.config or Path("configs") / f"{args.method}.json"
        config = json.loads(path.read_text())
        report = refit(args, config) if args.command in ("refit", "replay") else train(args, config)
    print(json.dumps(report, indent=2, allow_nan=False))
    if args.command in ("refit", "replay") and report["changed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
