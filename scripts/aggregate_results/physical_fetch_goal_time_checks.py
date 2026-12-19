"""Independent replay of the existing eight-probe FetchSlide goal-time records."""
from itertools import combinations
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts.aggregate_results import physical_fetch_goal_time as source
from scripts.aggregate_results import physical_fetch_load_audit as audit
from scripts.aggregate_results.physical_fetch_audit import CHECK, OUT, digest, hash_array, read, require


STATIC = ("first", "fifo", "coverage", "random", "fastest", "medium_fast", "central",
          "high_octile", "single_gain", "goal_cover")
WRITERS = ("projection", "secondary", "command", "singleton")
GOALS = np.arange(15)


def data():
    train, dev = [audit.bank(s) for s in ("train", "dev")]
    require(not np.intersect1d(train["seed"], dev["seed"]).size, "split overlap")
    for d in (train, dev):
        xyz = d["trace"][..., -1, 3:6]
        CHECK(xyz, d["end"][..., :3])
        displacement = xyz - d["history"][:, None, None, -1, 3:]
        distances = np.linalg.norm(displacement[..., None, :] - audit.GOALS, axis=-1)
        CHECK(distances, d["distance"])
        CHECK((distances < .05) & ~d["violation"][..., None], d["success"])
    bins, _, _ = audit.encode(train, train, True)
    _, x, _ = audit.encode(train, dev, True)
    return bins, train["success"].reshape(-1, 16, 15), x, dev["success"].reshape(-1, 16, 15)


class Replay:
    """Rebuild the probabilities from the training bank, caching unordered token sets."""

    def __init__(self, bins, train_y):
        self.targets = train_y.reshape(len(train_y), -1).astype(float)
        self.observed = np.empty((256, 15))
        self.lookup = {}
        self.cost = np.empty((256, len(bins)), dtype=int)
        for token in range(256):
            speed, code = divmod(token, 16)
            column = bins[:, speed]
            self.cost[token] = (column // 2 - code // 2) ** 2
            mask = column == code
            if not mask.any():
                mask = self.cost[token] == 0
            self.observed[token] = train_y[mask, speed, :].mean(0)
        self.rank = dict(command=self.observed, singleton=self.predict(np.arange(256)[:, None]).max(1))

    def predict(self, tokens):
        tokens = np.asarray(tokens, dtype=np.uint8)
        n, width = tokens.shape
        if not width:
            return np.broadcast_to(self.targets.mean(0).reshape(16, 15), (n, 16, 15))
        ordered = np.sort(tokens, axis=1)
        codes = ordered.astype(np.uint64) @ (np.uint64(256) ** np.arange(width, dtype=np.uint64))
        keys, idx, inverse = np.unique(codes, return_index=True, return_inverse=True)
        cache = self.lookup.setdefault(width, {})
        missing = [int(i) for i in idx if codes[i] not in cache]
        for start in range(0, len(missing), 512):
            ids = missing[start:start+512]
            batch = ordered[ids]
            costs = sum(self.cost[col] for col in batch.T)
            weights = np.exp(1.3 * (costs.min(1)[:, None] - costs))
            weights /= weights.sum(1)[:, None]
            estimate = (weights @ self.targets).reshape(len(ids), 16, 15)
            for j, row in enumerate(batch):
                estimate[j, row >> 4] = self.observed[row]
                cache[codes[ids[j]]] = estimate[j]
        return np.stack([cache[key] for key in keys])[inverse]


def trajectories(decoder, x, k, reveal, method):
    """Replay one decision per goal, including 15 identical paths until the split."""
    rows = np.arange(len(x) * 15)
    goal = rows % 15
    path = []
    memory = np.empty((len(rows), 0), np.uint8)
    for t, incoming in enumerate(x.T):
        pool = np.column_stack((memory, incoming[rows // 15]))
        if t < k:
            memory = pool
        elif method in decoder.rank:
            scores = decoder.rank[method][pool]
            scores = scores[rows, :, goal] if t >= reveal else scores.mean(-1)
            keep = []
            for _ in range(k):
                pick = scores.argmax(1)
                keep.append(pool[rows, pick])
                scores[rows, pick] = -np.inf
            memory = np.stack(keep, axis=1)
        else:
            full = decoder.predict(pool)
            best = np.full(len(rows), -np.inf)
            secondary = best.copy()
            memory = np.empty((len(rows), k), np.uint8)
            for drop in range(k + 1):
                candidate = np.delete(pool, drop, 1)
                acts = decoder.predict(candidate).argmax(1)
                values = full[rows[:, None], acts, GOALS]
                average = values.mean(1)
                score = average if t < reveal else values[rows, goal]
                use = score > best
                if method == "secondary" and t >= reveal:
                    use |= (score == best) & (average > secondary)
                memory[use], best[use], secondary[use] = candidate[use], score[use], average[use]
        require(np.all((memory[:, :, None] == pool[:, None, :]).sum(2) == 1), "evicted token reused")
        require(np.all(np.diff(np.sort(memory, axis=1), axis=1) > 0), "duplicate memory")
        snapshot = memory.reshape(len(x), 15, -1)
        if t < max(k, reveal):
            CHECK(snapshot, snapshot[:, :1].repeat(15, axis=1))
        path.append(snapshot)
    actions = decoder.predict(memory)[rows, :, goal].argmax(1).reshape(len(x), 15)
    return path, actions


def trace(decoder, x, k, reveal, method):
    original = source.select
    history = []

    def record(model, mem, token, goals, name, rank):
        t = k + len(history)
        require(name == method and model is decoder, "writer arguments")
        if t < reveal:
            require(goals is None, "premature disclosure")
            CHECK(token, x[:, t])
        else:
            CHECK(goals, np.tile(GOALS, len(x)))
            CHECK(token, x[:, t].repeat(15))
        updated = original(model, mem, token, goals, name, rank)
        history.append(updated.copy())
        return updated

    with patch.object(source, "select", record):
        actions, terminal, prefix = source.deploy(decoder, x, k, reveal, method, decoder.rank)
    require(len(history) == 8 - k, "missing overflow")
    return actions, terminal, prefix, history


def suffix_checks(decoder, x, k, reveal, method, path):
    ids = np.arange(k - 1, len(x), 27)
    comparisons = 0
    for cut in range(k + 1, 8):
        other = x[ids].copy()
        other[:, cut:] ^= 15
        require(np.all(other[:, cut:] != x[ids, cut:]), "unchanged suffix")
        *_, altered = trace(decoder, other, k, reveal, method)
        for t in range(k, cut):
            expected = path[t][ids]
            expected = expected[:, 0] if t < reveal else expected.reshape(-1, k)
            CHECK(altered[t-k], expected)
            comparisons += len(expected)
    return comparisons


def wins(y, actions):
    return y[np.arange(len(y))[:, None], actions, GOALS]


def bounds(decoder, x, y, k):
    best_shared = np.zeros(len(x), int)
    attainable = np.zeros((len(x), 15), bool)
    for n in range(k + 1):
        for ids in combinations(range(8), n):
            success = wins(y, decoder.predict(x[:, ids]).argmax(1))
            attainable |= success
            best_shared = np.maximum(best_shared, success.sum(1))
    return best_shared, attainable


def tie_order(decoder, x, y, stored):
    """Only two-slot midstream disclosure can reorder incumbents by a former score."""
    streams = x.repeat(15, 0)
    row = np.arange(len(streams))
    report = {}
    for name in ("command", "singleton"):
        memory = streams[:, :2]
        for t in range(2, 8):
            pool = np.column_stack((memory, streams[:, t]))
            values = decoder.rank[name][pool]
            scores = values.mean(2) if t < 4 else values[row, :, row % 15]
            drop = 2 - scores[:, ::-1].argmin(1)
            memory = pool[np.arange(3) != drop[:, None]].reshape(-1, 2)
        actions = decoder.predict(memory)[row, :, row % 15].argmax(1).reshape(-1, 15)
        original = stored["logs"][name]
        old_mem = np.asarray(original["memory"]).reshape(-1, 2)
        old_actions = np.asarray(original["actions"])
        previous = wins(y, old_actions)
        current = wins(y, actions)
        report[name] = dict(changed_subsets=int(np.any(np.sort(old_mem, 1) != np.sort(memory, 1), 1).sum()),
                            changed_actions=int((old_actions != actions).sum()), original_wins=int(previous.sum()),
                            chronological_wins=int(current.sum()), requests=int(actions.size),
                            change_pp=float(100*(current.mean() - previous.mean())))
    controls = {n:stored["metrics"][n]["mean"] for n in STATIC}
    controls.update({n:r["chronological_wins"]/r["requests"] for n, r in report.items()})
    return dict(bytes=2, disclosed_after=4, original="first current slot (incumbents can be score sorted)",
                sensitivity="first by acquisition time, with survivors stored chronologically",
                best_before=stored["best"], best_after=max(controls, key=controls.get), results=report)


def verify_metrics(raw, stored, counts):
    require(set(raw) == set(stored), "missing metric")
    errors = []
    for name, vector in raw.items():
        saved = stored[name]
        observed = np.r_[saved["families"], saved["mean"], saved["ci"]]
        expected = np.r_[vector, vector.mean(), np.quantile(counts @ vector / 48, [.025, .975])]
        np.testing.assert_allclose(observed, expected, rtol=0, atol=1e-12, err_msg=name)
        errors.append(np.max(np.abs(observed - expected)))
    return float(max(errors))


def audit_all():
    archive, previous = read("goal_time"), read("capacity")
    for record in (archive, previous):
        for name, sha in record["hashes"].items():
            file = Path(__file__).with_name(name) if name.endswith(".py") else OUT / name
            require(digest(file) == sha, name)
    bins, train_y, x, y = data()
    CHECK([hash_array(z) for z in (x, y, bins, train_y)], [previous["tokens"], previous["outcomes"],
          previous["inputs"]["training_bins"], previous["inputs"]["training_success"]])
    decoder = Replay(bins, train_y)
    draws = np.random.default_rng(191223).choice(48, size=(20000, 48))
    counts = np.zeros((20000, 48), dtype=np.int32)
    np.add.at(counts, (np.arange(20000)[:, None], draws), 1)
    rows, traces = [], {}
    for k in (1, 2):
        old = previous["results"][str(k)]["logs"]
        common = {}
        for name in (*STATIC, "recent", "full"):
            memory = np.asarray(old[name]["memory"], dtype=np.uint8)
            if name in STATIC:
                CHECK(memory, source.K.retain(x, source.E.Local(bins, train_y), k, name))
            else:
                CHECK(memory, x if name == "full" else x[:, :0])
            action = decoder.predict(memory).argmax(1)
            CHECK(action, old[name]["choices"])
            common[name] = wins(y, action).reshape(48, -1).mean(1)
        shared, separate = bounds(decoder, x, y, k)
        for reveal in (8, 4, 0):
            stored = archive["results"][str(k)][str(reveal)]
            stats = dict(common)
            stats["ceiling"] = (shared if reveal == 8 else separate.sum(1)).reshape(48, 9).sum(1) / 135
            n_writes = n_changed = 0
            for method in WRITERS:
                saved = stored["logs"][method]
                path, expected = trajectories(decoder, x, k, reveal, method)
                action, final, prefix, writes = trace(decoder, x, k, reveal, method)
                for t, result in enumerate(writes, start=k):
                    CHECK(result, path[t][:, 0] if t < reveal else path[t].reshape(-1, k))
                    n_writes += len(result)
                n_changed += suffix_checks(decoder, x, k, reveal, method, path)
                CHECK(prefix, path[max(k, reveal)-1][:, 0])
                CHECK(final, path[-1])
                CHECK(action, expected)
                CHECK(prefix, saved["prefix"])
                CHECK(action, saved["actions"])
                CHECK(final, saved["memory"])
                CHECK(saved["calls"], 1 + ((k+2)*(8-k) if method in WRITERS[:2] else 0))
                if reveal == 8 and method in WRITERS[:2]:
                    CHECK(final[:, 0], old["project"]["memory"])
                    CHECK(action, old["project"]["choices"])
                reward = wins(y, action)
                require(np.all(reward <= separate), "unreachable outcome")
                if reveal == 8:
                    require(np.all(reward.sum(1) <= shared), "late bound")
                stats[method] = reward.reshape(48, -1).mean(1)
                traces[f"{k}/{reveal}/{method}"] = hash_array(np.concatenate(path, axis=2))
            winner = max((*STATIC, "command", "singleton"), key=lambda s: stats[s].mean())
            require(winner == stored["best"], "wrong best control")
            stats["best"] = stats[winner]
            for name in ("projection", "secondary", "ceiling"):
                stats[name+"_lead"] = stats[name] - stats["best"]
                if name != "ceiling":
                    stats[name+"_margin"] = stats[name] - .3*stats["recent"] - .7*stats["full"]
            if reveal == 8:
                baseline = dict(stats)
            for name in ("projection", "secondary", "best", "projection_lead", "secondary_lead"):
                stats[name+"_change"] = stats[name] - baseline[name]
            err = verify_metrics(stats, stored["metrics"], counts)
            rows.append(dict(bytes=k, disclosed_after=reveal, first_goal_conditioned_overflow=(
                max(k, reveal)+1 if reveal < 8 else None), best=winner, intervals=len(stats),
                overflow_decisions=n_writes, changed_suffix_prefix_comparisons=n_changed,
                max_abs_error=err, goal_aware_actions_checked=len(WRITERS)*len(x)*15))
            print(rows[-1], flush=True)
    evidence = [Path(__file__), Path(audit.__file__), OUT/"goal_time.json", OUT/"goal_time.md",
                OUT/"capacity.json", Path(source.__file__)]
    return dict(status="replay passed; see ranking tie-order sensitivity", numpy=np.__version__,
                tie_order=tie_order(decoder, x, y, archive["results"]["2"]["4"]),
                training_setups=96, development_setups=48,
                samples_per_setup=135, bootstrap_draws=20000, bootstrap_seed=191223,
                bootstrap_unit="setup with 9 profiles and 15 goals, conditional on winning rule",
                prefix="Stored before first goal-conditioned overflow. At reveal 0 the actual initial memory is empty.",
                suffix="All 16 sampled streams per cell and cut after any nonterminal overflow. Flip all unobserved response bits, retain command tags.",
                static_actions_checked=len(common)*2*len(x)*15,
                decoder="Independent training probabilities and terminal decisions. Static policy writes replayed via original capacity controls.",
                rows=rows, expanded_path_sha256=traces, hashes={p.name:digest(p) for p in evidence})


if __name__ == "__main__":
    receipt = audit_all()
    path = OUT / "goal_time_checks.json"
    if path.exists():
        saved = read("goal_time_checks")
        for key in ("rows", "expanded_path_sha256"):
            require(saved[key] == receipt[key], f"replay changed in {key}")
    path.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
