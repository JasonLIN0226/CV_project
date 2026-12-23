"""Validate the development grid and lock one shared retention configuration."""
import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from scripts.train_scorer.unified_tuned import CELLS, CONFIGS, DEV_SEEDS, ROOT, source_hashes


SPLIT_SEED = 190921
TRAIN_GROUPS = {
    "gate/validation": range(512),
    "motion/stats": range(512),
    "pusht/clean": range(32, 992),
    "pusht/distractors": range(32, 992),
    "fetch/pickup": range(-48, 0),
}
LABELS = ("Cued turn", "Motion", "PushT clean", "PushT distractors", "FetchSlide")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def group_split(cell):
    groups = np.array(TRAIN_GROUPS[cell])
    dev = np.random.default_rng(SPLIT_SEED).permutation(groups)[:len(groups)//4]
    return np.setdiff1d(groups, dev).tolist(), np.sort(dev).tolist()


def json_bytes(x):
    return (json.dumps(x, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def unique_keys(pairs):
    result = dict(pairs)
    check(len(result) == len(pairs), "duplicate JSON key")
    return result


def nonnegative(value):
    return type(value) in (float, int) and math.isfinite(value) and value >= 0


def validate(d, cell, seed, cfg, sources, groups):
    check(isinstance(d, dict), "expected a JSON object")
    check(d["cell"] == cell and d["seed"] == seed and d["epochs"] == 30, "fit identity or epochs")
    check(json_bytes(d["config"]) == json_bytes(cfg), "configuration mismatch")
    check(d["sources"] == sources, "source or protocol mismatch")
    fit, dev = groups
    for key, expected in (("fit_groups", fit), ("dev_groups", dev)):
        check(d[key] == expected and all(type(i) is int for i in d[key]), f"incorrect {key}")
    siblings = {"gate": 2, "motion": 2, "pusht": 3, "fetch": 48}[cell.split("/")[0]]
    records = len(fit) * siblings
    settings = dict(actor_seed={17: 113, 29: 127}[seed], paths=16, width=128, budget=2,
                    batch_size=64, ntrain=records, smoke=False, device="cpu")
    for key, expected in settings.items():
        check(d[key] == expected, f"wrong training setting {key}")
    check([h["epoch"] for h in d["history"]] == list(range(1, 31)), "incomplete training")
    for h in d["history"]:
        epsilon = cfg["exploration"] * (30-h["epoch"]) / 29
        check(math.isclose(h["epsilon"], epsilon) and nonnegative(h["loss"]), "invalid training history")
    x = d["unit_loss"]
    check(isinstance(x, list) and len(x) == len(dev) and all(map(nonnegative, x)), "invalid unit losses")
    check(nonnegative(d["loss"]) and math.isclose(d["loss"], math.fsum(x)/len(x),
                                                 rel_tol=1e-6, abs_tol=1e-12), "loss differs from unit mean")
    if cell == "fetch/pickup":
        check(max(x) <= 1 and d["loss"] <= 1, "failure probability exceeds one")
    for key in ("steps", "visits", "forecasts", "decisions", "feature_dim", "parameters"):
        check(type(d[key]) is int and d[key] > 0, f"invalid {key}")
    check(d["forecasts"] <= d["visits"] <= d["decisions"], "inconsistent forecast counts")
    visits = d["decisions"] if cell.startswith("pusht/") else 30 * 16 * records
    check(d["visits"] == visits and d["steps"] % 30 == 0, "inconsistent training volume")
    check(nonnegative(d["seconds"]) and d["seconds"] > 0, "invalid time")
    check(nonnegative(d["gradient_nonzero_fraction"]) and d["gradient_nonzero_fraction"] <= 1,
          "invalid gradient fraction")
    check(type(d["job"]) in (str, int) and bool(d["job"]), "invalid job ID")
    return float(d["loss"])


def publish(path, content, *, immutable=False):
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        tmp = Path(temp.name)
        temp.write(content)
    try:
        if immutable:
            try:
                os.link(tmp, path)
            except FileExistsError:
                if path.read_bytes() != content:
                    raise FileExistsError(f"Refusing to change {path}")
        else:
            tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def collect(choices, sources, splits):
    losses, digests, missing, errors, shared = {}, {}, [], [], {}
    costs = {}
    for name, cfg in choices.items():
        losses[name] = {}
        costs[name] = dict(steps=0, visits=0, forecasts=0, decisions=0, seconds=0., nonzero_steps=0.)
        for cell in CELLS:
            env = cell.split("/")[0]
            losses[name][cell] = {}
            for seed in DEV_SEEDS:
                key = f"dev/{cell}/{seed}/{name}.json"
                try:
                    raw = (ROOT / key).read_bytes()
                    d = json.loads(raw, object_pairs_hook=unique_keys)
                    value = validate(d, cell, seed, cfg, sources[env], splits[cell])
                    shape = tuple(d[k] for k in ("steps", "decisions", "visits", "parameters", "feature_dim"))
                    check(shared.setdefault(cell, shape) == shape, "different capacity or training volume")
                except FileNotFoundError:
                    missing.append(key)
                except (KeyError, TypeError, ValueError, OverflowError) as err:
                    errors.append(f"{key} — {err}")
                else:
                    digests[key] = sha256(raw).hexdigest()
                    losses[name][cell][str(seed)] = value
                    for field in ("steps", "visits", "forecasts", "decisions", "seconds"):
                        costs[name][field] += d[field]
                    costs[name]["nonzero_steps"] += d["steps"] * d["gradient_nonzero_fraction"]
    return losses, digests, missing, errors, costs


def rank(losses):
    means = {name: {c: math.fsum(v.values())/len(v) for c, v in cells.items()}
             for name, cells in losses.items()}
    default = means[CONFIGS[0]["name"]]
    check(all(v > 0 for v in default.values()), "undefined ratio for zero default loss")
    rows = {}
    for name, cells in means.items():
        ratio = {c: v/default[c] for c, v in cells.items()}
        tasks = dict(gate=ratio["gate/validation"], motion=ratio["motion/stats"],
                     pusht=(ratio["pusht/clean"] + ratio["pusht/distractors"])/2, fetch=ratio["fetch/pickup"])
        score = math.fsum(tasks.values()) / 4
        check(math.isfinite(score), f"invalid relative loss for {name}")
        rows[name] = dict(mean_loss=cells, relative_loss=ratio, task_loss=tasks, score=score)
    return min(rows, key=lambda name: rows[name]["score"]), rows


def markdown(rows, winner, protocol, costs):
    lines = ["# Selection on the training split", "", f"Selected **{winner}** across all four tasks.",
             "", "Each cell averages greedy loss over the held-out quarter of training groups and both seeds. "
             "These groups are held out from selector fitting only. FetchSlide loss is the failure rate.",
             "", f"Divide each cell mean by the corresponding mean for **{CONFIGS[0]['name']}**. "
             "Average the two PushT ratios, then weight the four tasks equally. Lower is better. "
             "Exact ties follow configuration order.", ""]
    for key, heading in (("mean_loss", "Greedy loss"), ("relative_loss", "Loss relative to the default")):
        lines.extend([f"## {heading}", "", "| Configuration | " + " | ".join(LABELS)
                      + (" | Overall |" if key == "relative_loss" else " |"),
                      "|---|" + "---:|" * (len(LABELS) + (key == "relative_loss"))])
        for name, row in rows.items():
            values = [row[key][c] for c in TRAIN_GROUPS]
            if key == "relative_loss":
                values.append(row["score"])
            label = f"**{name}**" if name == winner else name
            lines.append(f"| {label} | " + " | ".join(f"{v:.8g}" for v in values) + " |")
        lines.append("")
    lines.extend(["## Tuning work", "", "Totals over five cells and two seeds per configuration. "
                  "The last column weights each optimizer step equally. Training time sums elapsed seconds "
                  "across jobs and excludes refitting.", "",
                  "| Configuration | Requests | After sharing | Training seconds | Nonzero gradients |",
                  "|---|---:|---:|---:|---:|"])
    for name, c in costs.items():
        lines.append(f"| {name} | {c['visits']:,} | {c['forecasts']:,} | {c['seconds']:,.1f} | "
                     f"{c['nonzero_steps']/c['steps']:.2%} |")
    lines.append("")
    selected = next(c for c in CONFIGS if c["name"] == winner)
    lines.extend(["## Selected settings", "", "```json", json.dumps(selected, indent=2), "```", "",
                  f"Protocol SHA256 `{protocol}`", "",
                  "The selection record contains the full configurations, split IDs, seed losses and file digests."])
    return "\n".join(lines) + "\n"


def main(partial=False):
    choices = {cfg["name"]: cfg for cfg in CONFIGS}
    check(len(choices) == len(CONFIGS) == 8 and all(n and Path(n).name == n for n in choices), "invalid grid")
    check(len(CELLS) == 5 and set(CELLS) == set(TRAIN_GROUPS) and list(DEV_SEEDS) == [17, 29],
          "unexpected tasks or development seeds")
    protocol = sha256((ROOT / "protocol.md").read_bytes()).hexdigest()
    sources = {env: source_hashes(env) for env in ("gate", "motion", "pusht", "fetch")}
    check(all(h["protocol.md"] == protocol for h in sources.values()), "protocol absent from source hashes")
    splits = {cell: group_split(cell) for cell in CELLS}
    losses, digests, missing, errors, costs = collect(choices, sources, splits)
    print(f"{len(digests)}/80 verified, {len(missing)} pending, {len(errors)} invalid")
    if partial:
        lines = ["# Development grid progress", "", f"{len(digests)} of 80 fits verified. No selection made."]
        for heading, items in (("Pending", missing), ("Invalid", errors)):
            if items:
                lines.extend(["", f"## {heading}", "", *(f"- {s}" for s in items)])
        publish(ROOT / "progress.md", ("\n".join(lines) + "\n").encode())
        check(not errors, "\n".join(errors))
        return
    check(len(digests) == 80 and not errors and not missing, "\n".join(errors + missing))
    winner, rows = rank(losses)
    result = dict(config=choices[winner], protocol=protocol, sources=sources, configs=CONFIGS,
                  selector_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                  dev_seeds=DEV_SEEDS, cells=CELLS, split_seed=SPLIT_SEED,
                  dev_groups={c: g[1] for c, g in splits.items()}, input_sha256=digests,
                  seed_losses=losses, scores=rows, score=rows[winner]["score"], costs=costs,
                  rule="Mean of four task ratios, averaging both PushT ratios first. Ties follow configs order.")
    publish(ROOT / "selection.json", json_bytes(result), immutable=True)
    publish(ROOT / "tuning.md", markdown(rows, winner, protocol, costs).encode())
    print(f"Selected {winner} at {rows[winner]['score']:.9g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true", help="Report grid coverage only. Never select a fit.")
    main(parser.parse_args().partial)
