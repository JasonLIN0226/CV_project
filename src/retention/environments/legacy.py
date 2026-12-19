"""Replay both historical panels from saved validation outcomes and frozen per-fit measurements."""

from pathlib import Path

import numpy as np

from ._replay import load, validate

SEEDS = (17, 29, 43)
MODELS = ("multihead", "item_attention")
COUNTS = {"R": 576, "D": 576, "S": 2304}
SINGLE = {
    "attention",
    "fifo",
    "full_set_sensitivity",
    "oracle",
    "three_cards",
    "pafu_teacher_top2",
    "fm_teacher_top2",
}


def _gate(x, reference):
    methods = x["gate_methods"].tolist()
    pairs = x["gate_pairs"]
    routes, mse, cues = (x[f"gate_{name}"] for name in ("routes", "mse", "cues"))
    if (
        methods != sorted([*reference, "weaver_sparse"])
        or pairs.shape != (192,)
        or not np.array_equal(np.unique(pairs, return_counts=True)[1], np.full(96, 2))
    ):
        raise ValueError("Gate cohort mismatch")
    if any(a.shape != (20, 3, 192, 2) for a in (routes, mse, cues)):
        raise ValueError("Gate requires three seeds and two horizons")
    if not np.isin(routes, [0, 1]).all() or not np.isfinite(mse).all() or (mse < 0).any():
        raise ValueError("Invalid Gate outcomes")
    rows = {}
    for i, name in enumerate(methods):
        no_ids = name in ("pacc_full", "pacc_recurrent")
        if not np.isin(cues[i], [-1] if no_ids else [0, 1]).all():
            raise ValueError(f"Unexpected cue indicators for {name}")
        row = dict(
            route_accuracy=float(routes[i].mean()),
            normalized_mse=float(mse[i].mean(dtype=np.float64)),
            cue_kept=None if no_ids else float(cues[i].mean()),
            route_accuracy_by_seed={str(seed): float(y.mean()) for seed, y in zip(SEEDS, routes[i])},
        )
        if name in reference:
            for k, v in reference[name].items():
                if v is not None:
                    validate(row[k], v, f"gate.{name}.{k}")
        rows[name] = row
    return dict(validation_episodes=len(pairs), pairs=96, horizons=[3, 6], policies=rows)


def _synergy(x, reference):
    methods = x["synergy_methods"].tolist()
    regret, lost = x["synergy_regret"], x["synergy_lost"]
    if any(a.shape != (2, 19, 3, 3) for a in (regret, lost)):
        raise ValueError("Expected two Synergy models and per-fit R/D/S costs")
    outcomes = {}
    for m, model in enumerate(MODELS):
        if methods != sorted(reference[model]):
            raise ValueError("Unexpected Synergy methods")
        rows = {}
        for j, name in enumerate(methods):
            n = 1 if name in SINGLE else len(SEEDS)
            missing = name in ("pacc", "three_cards")
            for arr, length in ((regret, n), (lost, 0 if missing else n)):
                if not np.isfinite(arr[m, j, :length]).all() or not np.isnan(arr[m, j, length:]).all():
                    raise ValueError(f"Missing or extra Synergy scores for {model}/{name}")
            rows[name] = {}
            for k, (regime, size) in enumerate(COUNTS.items()):
                costs = regret[m, j, :n, k]
                rates = lost[m, j, :n, k]
                ref = reference[model][name][regime]
                if not missing:
                    if (
                        (rates < 0).any()
                        or (rates > 1).any()
                        or not np.allclose(rates * size, np.rint(rates * size))
                    ):
                        raise ValueError("Invalid lost evidence rate")
                    validate(float(rates.mean()), ref["needed_evidence_lost"])
                # The archive records an appearance-only discrepancy on the S split.
                tol = 6e-5 if name == "appearance_only_student" and regime == "S" else 1e-7
                value = float(costs.mean())
                delta = value - ref["regret"]
                if abs(delta) > tol:
                    raise ValueError(f"Synergy replay mismatch for {model}/{name}/{regime}")
                rows[name][regime] = dict(
                    regret=value,
                    regret_by_fit=costs.tolist(),
                    reference_delta=delta,
                    needed_evidence_lost=None if missing else float(rates.mean()),
                )
        outcomes[model] = rows
    return dict(confirmation_records=sum(COUNTS.values()), counts=COUNTS.copy(), models=outcomes)


def verify(root: Path) -> dict:
    """Verify the published route percentages and multihead S-regret panel values."""
    x, ref = load(Path(root))
    result = {"gate": _gate(x, ref["gate"]), "synergy": _synergy(x, ref["synergy"])}
    for task in result:
        spec = ref["panels"][task]
        if task == "gate":
            rates = result[task]["policies"]
            values = {
                k: round(100 * rates[name]["route_accuracy"], 2) for k, name in spec["labels"].items()
            }
        else:
            costs = result[task]["models"]["multihead"]
            values = {k: round(costs[name]["S"]["regret"], 4) for k, name in spec["labels"].items()}
        validate(values, spec["values"], task + ".panel")
        result[task].update(seeds=list(SEEDS), panel=values)
    return result
