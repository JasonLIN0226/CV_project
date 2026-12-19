"""Compare the registered Motion teacher with the archived minimum-MSE pair on ordinary validation."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np


def cue_alignment(cue, cost, validation):
    critical = cue.sum(axis=1) == 2
    cheapest = cost == cost.min(axis=1, keepdims=True)
    safe_fraction = ((~cue & cheapest).sum(axis=1) / cheapest.sum(axis=1))[critical]
    with np.load(validation / "raw_teacher_losses.npz") as raw:
        per_reader = raw["use_time_position"].mean(axis=-1)
    if not np.allclose(per_reader.mean(axis=0), cost, rtol=1e-12, atol=1e-12):
        raise ValueError("Per-reader losses do not reproduce the ensemble deletion costs")
    nonflat = critical & (np.ptp(cost, axis=1) > 0)
    minima = per_reader == per_reader.min(axis=-1, keepdims=True)
    common = minima.all(axis=0).any(axis=1)
    return {
        "two_cues_available": int(critical.sum()),
        "teacher_preserves_both_ties_averaged": float(safe_fraction.mean()),
        "nonflat_two_cue_states": int(nonflat.sum()),
        "nonflat_with_a_cheapest_deletion_shared_by_all_readers": int(common[nonflat].sum()),
    }


def identical_sibling_inputs(states, cost, validation, cue, query):
    groups = defaultdict(list)
    for i, row in enumerate(states):
        groups[row["pair_id"], row["behavior"], row["clock"]].append(i)
    identical = []
    with np.load(validation / "inputs.npz") as data:
        items, context = data["items"], data["context"]
        for left, right in groups.values():
            if states[left]["episode_id"] == states[right]["episode_id"]:
                raise ValueError("Matched two records from the same sibling")
            if np.array_equal(items[left], items[right]) and np.array_equal(context[left], context[right]):
                if states[left]["pool"] != states[right]["pool"]:
                    raise ValueError("Identical inputs have different candidate order")
                identical.append((left, right))
    indices = np.asarray(identical)
    costs = cost[indices]
    minima = costs == costs.min(axis=-1, keepdims=True)
    disagree = ~minima.all(axis=1).any(axis=-1)
    informative = (np.ptp(costs, axis=-1) > 0).any(axis=1)
    one_cue = (cue[indices].sum(axis=-1) == 1).all(axis=1)
    terminal = np.array([states[left]["clock"] == query[states[left]["episode_id"]] for left, _ in identical])
    return {
        "matched_sibling_decisions": len(groups),
        "identical_input_pairs": len(identical),
        "informative_identical_pairs": int(informative.sum()),
        "pairs_without_a_common_cheapest_deletion": int(disagree.sum()),
        "identical_pairs_with_one_cue_per_sibling": int(one_cue.sum()),
        "one_cue_pairs_without_common_cheapest_deletion": int((one_cue & disagree).sum()),
        "identical_terminal_pairs": int(terminal.sum()),
        "terminal_pairs_without_common_cheapest_deletion": int((terminal & disagree).sum()),
        "per_sibling_best_mse": float(costs.min(axis=-1).mean()),
        "best_shared_deletion_mse": float(costs.mean(axis=1).min(axis=-1).mean()),
    }


def compare(evidence, parent_types):
    validation = evidence / "labels" / "validation"
    ordinary = evidence / "online" / "ordinary"
    states = json.loads((validation / "states.json").read_text())["records"]
    with np.load(validation / "labels.npz") as labels:
        cost = labels["use_time_position"]
        local_cost = labels["local_position"]

    def traces(method):
        return json.loads((ordinary / "traces" / method / "seed_17.json").read_text())["rows"]

    reference = traces("reference_posthoc_best")
    query = {row["episode_id"]: row["trace"][-1][0] for row in traces("baseline_attention")}
    with np.load(ordinary / "raw_losses" / "reference_posthoc_best.npz") as losses:
        position = losses["position"][0]
        episode_loss = position.mean(axis=(0, 3)).ravel()
        scene_ids = losses["pair_ids"].repeat(position.shape[2])
    oracle = {
        row["episode_id"]: (set(row["kept"]), loss, scene_id)
        for row, loss, scene_id in zip(reference, episode_loss, scene_ids, strict=True)
    }
    if set(query) != set(oracle) or len(oracle) != len(reference):
        raise ValueError("Oracle and attention traces reference different episodes or repeat an episode")
    if cost.shape != (len(states), 3) or local_cost.shape != cost.shape:
        raise ValueError("Expected three deletion costs per recorded state")
    typed = {
        row["parent_id"]: row["types"]
        for row in json.loads(parent_types.read_text())["records"] if row["split"] == "validation"
    }
    cue = np.array([[kind in {"P", "E"} for kind in typed[row["id"]]] for row in states])

    reachable = []
    contested = []
    terminal = []
    safe_fraction = []
    random_fraction = []
    for i, state in enumerate(states):
        episode = state["episode_id"]
        best_pair, best_loss, scene = oracle[episode]
        clock, pool = state["clock"], state["pool"]
        if state["pair_id"] != scene or max(pool) != clock - 4:
            raise ValueError(f"State and oracle do not align for {state['id']}")
        if clock == query[episode]:
            terminal.append(i)
        future = range(clock - 3, query[episode] - 3)
        if not best_pair.issubset(set(pool).union(future)):
            continue
        row = (scene, cost[i].min(), best_loss)
        reachable.append(row)
        if best_pair.intersection(pool):
            contested.append(row)
            safe = np.array([frame not in best_pair for frame in pool])
            safe_fraction.append(safe[cost[i] == cost[i].min()].mean())
            random_fraction.append(safe.mean())

    def summarize(rows):
        scenes, teacher, optimal = zip(*rows)
        if np.any(np.asarray(teacher) < np.asarray(optimal) - 1e-9):
            raise ValueError("Recorded continuation beats the exhaustive minimum on the same episode")
        return {
            "states": len(rows),
            "scene_pairs": len(set(scenes)),
            "teacher_then_attention_mse": float(np.mean(teacher)),
            "optimal_continuation_mse": float(np.mean(optimal)),
        }

    return {
        "episodes": len(oracle),
        "states": len(states),
        "all_three_costs_tied": int((np.ptp(cost, axis=1) == 0).sum()),
        "terminal_states": len(terminal),
        "terminal_max_abs_cost_error": float(np.abs(cost[terminal] - local_cost[terminal]).max()),
        "semantic_cue_pair": cue_alignment(cue, cost, validation),
        "sibling_agreement": identical_sibling_inputs(states, cost, validation, cue, query),
        "archived_best_pair_reachable": summarize(reachable),
        "can_lose_archived_best_pair_on_this_deletion": {
            **summarize(contested),
            "teacher_preserves_pair_ties_averaged": float(np.mean(safe_fraction)),
            "uniform_deletion_preserves_pair": float(np.mean(random_fraction)),
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    motion = Path(__file__).resolve().parents[2] / "results" / "motion_v2"
    root = motion / "step3_4_recovery1" / "terminal_evidence" / "repo"
    parser.add_argument("--evidence", type=Path, default=root / "results" / "motion_v2" / "step3_4_recovery1" / "gpu")
    parser.add_argument("--parent-types", type=Path, default=motion / "posthoc_20261109" / "parent_types.json")
    args = parser.parse_args()
    print(json.dumps(compare(args.evidence, args.parent_types), indent=2))
