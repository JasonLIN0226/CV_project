"""Exploratory all-query decomposition of paired cold mixed MPS forecasts on CPU."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from scripts.aggregate_results import acquisition_learned_mac as R

A, S, T, X = R.A, R.S, R.T, R.X
FIRST = X.F.FIRST
PANELS = ("mixed", "early", "terminal")
NAMES = {
    "real_to_target": "Observed training · MSE(R, Y)",
    "imitation_to_target": "Imitation training · MSE(I, Y)",
    "reference_to_target": "Full history · MSE(T, Y)",
    "real_to_reference": "MSE(R, T)",
    "imitation_to_reference": "MSE(I, T)",
    "delta_imitation": "Distance difference · MSE(R, T) − MSE(I, T)",
    "cross": "Residual alignment · 2〈R − I, T − Y〉",
    "delta_real": "Observed difference · MSE(R, Y) − MSE(I, Y)",
    "forecast_distance": "Squared forecast distance · MSE(R, I)",
    "disagreement": "Fraction of different retained pairs",
}


def identity(real, imitate, dense, y, squared, gram, basis):
    r, i, t, y, squared = [x.double() for x in (real, imitate, dense, y, squared)]
    width = basis.shape[0]

    def norm(x):
        return ((x @ gram)*x).sum(-1)/width

    def mse(x):
        return norm(x) + (squared - 2*(x*y).sum(-1))/width

    rt, it, ry, iy = norm(r-t), norm(i-t), mse(r), mse(i)
    cross = 2*((r-i)*(t @ gram-y)).sum(-1)/width
    decoded = 2*(((r-i) @ basis.T)*(t @ basis.T)).mean(-1) - 2*((r-i)*y).sum(-1)/width
    residual = (ry-iy)-(rt-it)-cross
    torch.testing.assert_close(residual, torch.zeros_like(residual), rtol=0, atol=1e-10)
    torch.testing.assert_close(cross, decoded, rtol=0, atol=5e-5)
    return dict(real_to_target=ry, imitation_to_target=iy, reference_to_target=mse(t),
                real_to_reference=rt, imitation_to_reference=it, delta_imitation=rt-it, cross=cross,
                delta_real=ry-iy, forecast_distance=norm(r-i)), dict(
                    identity=float(residual.abs().max()), decoded_cross=float((cross-decoded).abs().max()))


def trace(inputs, selector, kept):
    q = inputs["q"]
    pools, terminal = X.W.rollout(inputs, torch.arange(len(q)), selector)
    torch.testing.assert_close(terminal, torch.as_tensor(kept))
    path = torch.cat((pools[:, 1:, :2], terminal[:, None, :]), dim=1)
    clocks = torch.arange(FIRST, int(q.max())+1)
    valid = clocks[None, :] <= q[:, None]
    legal = ((path[:, :, 0] >= 0) & (path[:, :, 0] < path[:, :, 1])
             & (path[:, :, 1] <= clocks[None, :]-A.R)
             & (path[..., None] == pools[:, :, None, :]).any(-1).all(-1))
    if not legal[valid].all() or not torch.equal(path[torch.arange(len(q)), q-FIRST], terminal):
        raise ValueError("Illegal retained pair or inconsistent terminal memory")
    return path


def collapse(values, q):
    if int(q.min()) <= FIRST:
        raise ValueError("Each episode must include earlier queries")
    rows = torch.arange(len(q))
    final = values[rows, q-FIRST]
    earlier = torch.arange(values.shape[1])[None, :] < (q-FIRST)[:, None]
    early = values.masked_fill(~earlier[:, :, None], 0.).sum(1)/(q-FIRST)[:, None]
    return dict(early=early.numpy(), terminal=final.numpy(), mixed=((early+final)/2).numpy())


def check_scores(collapsed, scores):
    worst = {}
    for arm, name in zip(T.ARMS, ("real_to_target", "imitation_to_target")):
        worst[arm] = {}
        for panel in PANELS:
            actual = collapsed[name][panel].mean(1)
            reported = np.asarray(scores[arm][panel])
            np.testing.assert_allclose(actual, reported, rtol=0, atol=5e-5)
            worst[arm][panel] = float(np.abs(actual-reported).max())
    return worst


@torch.no_grad()
def replay(version, seed, packet, val, targets, b):
    root = S.DATA / X.T.SOURCE / version
    (base, adapter), _ = X.T.restore(root, seed, "cpu")
    inputs = {k: val[k] for k in T.H.I.INPUTS}
    q = inputs["q"]
    folder = T.CACHE / version / f"reader_{seed}"
    paths = []
    for arm in T.ARMS:
        model = T.F.R.Scorer()
        model.load_state_dict(A.load(folder / f"{arm}.pt", "cpu"))
        paths.append(trace(inputs, model.eval(), packet["scores"][arm]["kept"]))
    gram, basis, offset = [b[k].double() for k in ("gram", "basis", "offset")]
    series = {k: torch.zeros((len(q), int(q.max())-FIRST+1, 2), dtype=torch.float64) for k in NAMES}
    audit = dict(queries=0, snapshots=0, identity=0., decoded_cross=0., decoded_snapshots=0.)
    for clock in range(FIRST, int(q.max())+1):
        rows = torch.where(q >= clock)[0]
        times = torch.full_like(rows, clock)
        ctx = A.context(inputs, rows, times)
        recent = base(ctx)

        def forecast(idx, mask):
            return recent + adapter(ctx, A.slots(inputs, rows, times, idx, mask), mask)

        pairs = [path[rows, clock-FIRST] for path in paths]
        r, i = [forecast(idx, torch.ones_like(idx, dtype=torch.bool)) for idx in pairs]
        t = forecast(*A.slot_indices(times, "full"))
        values, errors = identity(r, i, t, targets["y"][rows, clock], targets["squared"][rows, clock], gram, basis)
        for k, value in errors.items():
            audit[k] = max(audit[k], value)
        values["disagreement"] = (pairs[0] != pairs[1]).any(1, keepdim=True).expand(-1, 2)
        for name, value in values.items():
            series[name][rows, clock-FIRST] = value.double()
        audit["queries"] += len(rows)
        for gap, key in ((0, "target"), (20, "target_control")):
            mask = q[rows] == clock+gap
            if mask.any():
                actual = val[key][rows[mask]].double()
                forecasts = [x[mask].double() @ basis.T + offset for x in (r, i, t)]
                decoded = T.H.I.identity(*forecasts, actual)
                for name in ("real_to_target", "imitation_to_target"):
                    pred = forecasts[int(name == "imitation_to_target")]
                    decoded[name] = (pred-actual).square().mean(-1)
                for name in decoded.keys() & values.keys():
                    error = (decoded[name]-values[name][mask]).abs().max()
                    audit["decoded_snapshots"] = max(audit["decoded_snapshots"], float(error))
                    torch.testing.assert_close(decoded[name], values[name][mask], rtol=0, atol=5e-5)
                audit["snapshots"] += int(mask.sum())
    if audit["queries"] != packet["development"]["queries"] or audit["snapshots"] != 2*len(q):
        raise ValueError("Incomplete clock coverage")
    collapsed = {k: collapse(v, q) for k, v in series.items()}
    audit["max_episode_difference"] = check_scores(collapsed, packet["scores"])
    audit["seed"] = seed
    audit["final_pairs_matched"] = len(q)*len(paths)
    return collapsed, audit


def summarize(packs, groups):
    names = sorted(set(groups))
    idx = np.stack([np.flatnonzero(np.asarray(groups) == g) for g in names])
    if idx.shape != (32, 3):
        raise ValueError("Unexpected family grouping")
    draws = np.random.default_rng(65433).integers(0, 32, (20000, 32))
    results = {}
    for panel in PANELS:
        stats = {}
        for key in NAMES:
            a = np.stack([pack[key][panel] for pack in packs])
            if a.shape != (len(packs), 96, 2) or not np.isfinite(a).all():
                raise ValueError("Incomplete or invalid forecast values")
            fam = a[:, idx].mean((2, 3))
            paired = R.H.paired(fam, draws)
            stats[key] = dict(mean=paired["diff"], lo=paired["lo"], hi=paired["hi"],
                              by_family=fam.mean(0).tolist(), by_seed=paired["seed_diff"],
                              by_seed_family=fam.tolist(), by_horizon=a.mean((0, 1)).tolist())
        results[panel] = stats
    return names, results


def completed(version, seeds):
    if not seeds or seeds != R.ORDER[:len(seeds)]:
        raise ValueError("Use the registered MPS seed order")
    path = T.OUT / f"summary_{version}_{len(seeds)}.json"
    files = [T.OUT / version / f"targets_{seed}.json" for seed in seeds]
    if not path.is_file() or not all(f.is_file() for f in files):
        raise FileNotFoundError("Wait for saved paired MPS scores and complete target receipts")
    saved = R.read(path)
    if saved != json.loads(json.dumps(R.aggregate(version, seeds), allow_nan=False)):
        raise ValueError("Saved paired MPS scores changed")
    return saved, path, files


def analyze(version, seeds):
    start = time.perf_counter()
    saved, path, files = completed(version, seeds)
    val = A.load(S.DATA / X.T.SOURCE / version / "validation.pt", "cpu")
    b = A.load(S.DATA / X.T.SOURCE / version / "bases.pt", "cpu")
    targets, receipt = X.targets(T.L.ARGS, version, "validation", val, "cpu")
    if receipt != saved["development"]:
        raise ValueError("Different development targets")
    packs, audits = [], []
    for seed, file, source in zip(seeds, files, saved["data"]["fits"]):
        if A.sha(file) != source["targets_sha256"]:
            raise ValueError("Changed target receipt")
        pack, audit = replay(version, seed, R.read(file), val, targets, b)
        audit["targets_sha256"] = source["targets_sha256"]
        packs.append(pack)
        audits.append(audit)
    names, stats = summarize(packs, saved["families"])
    for panel in PANELS:
        expected = saved["data"]["contrasts"][panel][R.OBS][R.IMIT]
        actual = stats[panel]["delta_real"]
        np.testing.assert_allclose([actual["mean"], actual["lo"], actual["hi"]],
                                   [expected["diff"], expected["lo"], expected["hi"]], rtol=0, atol=5e-5)
    return dict(version=version, exploratory=True, seed_pairs=saved["seed_pairs"], families=names,
                bootstrap=65433, draws=20000, horizons=A.HORIZONS, source=path.name, source_sha256=A.sha(path),
                code_sha256=A.sha(Path(__file__)), training="mps", replay="cpu", threads=torch.get_num_threads(),
                checks=audits, results=stats, seconds=time.perf_counter()-start)


def render(result, filename):
    pairs = ", ".join(f"{x}/{y}" for x, y in result["seed_pairs"])
    stats, checks = result["results"], result["checks"]
    count = len(checks)
    mixed = stats["mixed"]
    delta = mixed["delta_real"]
    verdict = ("favors observed futures" if delta["hi"] < 0 else
               "favors imitation" if delta["lo"] > 0 else "includes zero")
    lines = [f"# Exploratory forecast decomposition · {R.NAMES[result['version']]}", "",
             f"[Paired MPS scores]({result['source']}) · [Per-family values and checks]({filename})", "",
             f"The greedy selectors kept different pairs at a mixed-weighted rate of {mixed['disagreement']['mean']:.1%}. "
             f"The mixed error difference of {delta['mean']:+.6f} splits into "
             f"{mixed['delta_imitation']['mean']:+.6f} from distance to the dense forecast and "
             f"{mixed['cross']['mean']:+.6f} from residual alignment. The paired interval for the total {verdict}.", "",
             f"{count} of 3 frozen world-model and selector seed pairs ({pairs}). R uses observed futures for "
             "training. I imitates full history. T forecasts from every eligible frame, and Y is the observed future. "
             "Within a seed pair both selectors start from the same random weights. They use projected observations, "
             "ages and past actions to keep two historical slots. The frozen world model also receives four recent "
             "observations and the planned actions.", "",
             "MSE(R, Y) − MSE(I, Y) = MSE(R, T) − MSE(I, T) + 2〈R − I, T − Y〉.", "",
             "Negative differences favor observed-future training. A negative alignment term means that the move "
             "from I to R points toward the error correction Y − T on average. The identity describes the saved "
             "forecasts. It cannot establish causality, conditional-mean accuracy or physical decision quality.", "",
             "| Quantity | Mixed | Earlier | Final |", "|---|---:|---:|---:|"]
    for name, label in NAMES.items():
        cells = []
        for panel in PANELS:
            v = stats[panel][name]
            cells.append(f"{v['mean']:.6f} [{v['lo']:.6f}, {v['hi']:.6f}]")
        lines.append("| "+" | ".join([label, *cells])+" |")
    error = max(max(m.values()) for c in checks for m in c["max_episode_difference"].values())
    lines += ["", "Forecast errors and inner products average over 5,120 standardized features and both +6 "
              "and +12 horizons. Earlier averages valid nonfinal queries within episode. Mixed weights earlier "
              "and final equally. Disagreement counts different retained pairs with the same clock weights.", "",
              "Paired 95% intervals use 20,000 whole-family bootstrap draws with seed 65433. Each of 32 reused "
              "development families averages three siblings and the fitted seeds. Intervals condition on these "
              "fits and are unadjusted across comparisons.", "",
              f"CPU replay covered {sum(c['queries'] for c in checks):,} episode queries. All "
              f"{sum(c['final_pairs_matched'] for c in checks)} final retained pairs matched. Largest episode "
              f"MSE discrepancy was {error:.3g}. Float64 Gram calculations gave a maximum identity residual of "
              f"{max(c['identity'] for c in checks):.3g}. Independently decoding the forecast component of the "
              f"cross term differed by at most {max(c['decoded_cross'] for c in checks):.3g}. At the final query "
              "and 20 clocks earlier the stored full-dimensional targets permit a direct check of both losses "
              f"and the decomposition, with maximum discrepancy {max(c['decoded_snapshots'] for c in checks):.3g}.", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True, choices=R.NAMES)
    parser.add_argument("--seeds", type=int, nargs="+", required=True, choices=R.ORDER)
    args = parser.parse_args()
    sys.addaudithook(R.guard)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    name = T.OUT / f"identity_{args.version}_{len(args.seeds)}"
    summary, markdown = name.with_suffix(".json"), name.with_suffix(".md")
    if summary.exists() or markdown.exists():
        raise FileExistsError("Preserving existing identity output")
    result = analyze(args.version, args.seeds)
    text = render(result, summary.name)
    X.write_json(summary, result)
    markdown.write_text(text)
    print(text)
