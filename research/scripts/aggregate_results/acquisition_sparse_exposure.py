"""Exact post-fit stochastic marker exposure for the six independent CPU cold4 fits."""
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from scripts.aggregate_results import acquisition_sparse_survival as S
from scripts.train_scorer import acquisition_sparse_local as local


R = local.R
A, X, F = R.A, R.X, R.F
K_VALUES = (4, 16)
SNAPSHOTS = ("initial", "final")
require = S.require


def verify_fits(cache):
    """The six training receipts, selectors and initial seeds are checked before evaluation."""
    files = {(v,seed):cache/f"cold4_{v}_{seed}.pt" for v in S.VERSIONS for seed in S.SEEDS}
    missing = [p.name for p in files.values() if not p.is_file() or not p.with_suffix(".json").is_file()]
    if missing:
        raise FileNotFoundError("Incomplete CPU cold4 grid. Missing checkpoint or receipt for " + ", ".join(missing))
    verified = {}
    for (v,seed), path in files.items():
        fit = json.loads(path.with_suffix(".json").read_text())
        sig, info = fit["signature"], fit["train"]
        require((sig["arm"],sig["version"],sig["seed"],sig["actor"],sig["gpu"]) ==
                ("cold4",v,seed,S.SEEDS[seed],"cpu"), "Cold4 training signature")
        S.check_schedule(info, 4)
        require(sig["torch"] == str(torch.__version__) and fit["checkpoint"] == A.sha(path),
                "Changed environment or checkpoint")
        for module in (A, A.DP, X, F, F.R):
            source = Path(module.__file__).resolve()
            require(sig["source"][str(source.relative_to(R.ROOT))] == A.sha(source), "Changed policy source")
        torch.manual_seed(sig["actor"])
        initial = F.R.Scorer().eval()
        digest = X.digest(torch.cat([p.detach().flatten() for p in initial.parameters()]))
        require(sig["initial"] == digest, "Cold initialization differs")
        final = F.R.Scorer().eval()
        final.load_state_dict(A.load(path, "cpu"))
        require(all(torch.isfinite(p).all() for p in final.parameters()), "Invalid fitted selector")
        verified[v,seed] = (fit, dict(initial=initial, final=final))
    return verified


@torch.no_grad()
def greedy_check(net, d, expected):
    """Reproduce the active-row order and greedy slots in the CPU sparse archive."""
    order = d["q"].argsort(descending=True, stable=True)
    memory = torch.arange(2).expand(len(order), -1)
    saved = torch.as_tensor(expected)
    checked = 0
    for t in range(S.FIRST, int(d["q"].max())+1):
        rows = order[:int((d["q"] >= t).sum())]
        clock = torch.full_like(rows, t)
        pool = torch.column_stack((memory[:len(rows)], clock-A.R))
        drop = net(A.features(d, rows, clock, pool)).argmax(1)
        keep = torch.arange(3)[None] != drop[:,None]
        memory = pool[keep].reshape(-1, 2)
        require(torch.equal(memory, saved[rows, t-S.FIRST]), "Changed greedy checkpoint path")
        checked += len(rows)
    return checked


@torch.no_grad()
def occupancy(model, d, marks, chunk=12):
    """Forward policy masses over pair states. Marks score masses and never enter logits."""
    require(set(d) == R.Z.INPUTS and A.R == S.RECENT and F.FIRST == S.FIRST, "Selector input contract")
    require(next(model.parameters()).dtype == torch.float64 and chunk > 0, "Double policy required")
    q = d["q"]
    marks = torch.as_tensor(marks)
    require(marks.shape == (len(q),3) and marks.dtype == torch.long
            and (marks.diff(dim=1) == 1).all() and (marks[:,0]+A.R >= S.FIRST).all()
            and (marks[:,-1]+A.R <= q).all(), "Invalid marker clocks")
    last = marks[:,-1] + A.R
    admission, hit, miss = torch.full((3,len(q)), float("nan"), dtype=torch.float64)
    max_mass_error = max_logit_error = max_increase = 0.
    calls = states = 0
    start = perf_counter()
    for ordered in q.argsort(descending=True, stable=True).split(chunk):
        mass = torch.ones((len(ordered),1), dtype=torch.float64)
        previous = torch.ones(len(ordered), dtype=torch.float64)
        for clock in range(S.FIRST, int(q[ordered[0]])+1):
            rows = ordered[q[ordered] >= clock]
            n = len(rows)
            scores, branch = X.logits(model, d, rows, clock)
            i, j, _, _ = A.DP.geometry(clock, rows.device)
            probe = (rows*13 + clock) % len(i)
            t = torch.full_like(rows, clock)
            candidates = torch.stack((i[probe],j[probe],t-A.R), 1)
            direct = model(A.features(d, rows, t, candidates))
            error = (scores[torch.arange(n),probe]-direct).abs().max()
            require(torch.isfinite(error) and error < 1e-9, "Factorized logits changed")
            max_logit_error = max(max_logit_error, float(error))
            calls += n
            states += n * len(i)
            left, right = F.pairs(clock-A.R+1, rows.device)
            flow = mass[:n,:,None] * scores.softmax(-1)
            mass = flow.new_zeros(n, len(left))
            mass.scatter_add_(1, branch.reshape(1,-1).expand(n,-1), flow.flatten(1))
            error = (mass.sum(1)-1).abs().max()
            require(torch.isfinite(error) and error < 1e-11, "Probability mass drift")
            max_mass_error = max(max_mass_error, float(error))
            begin, end = marks[rows,0,None], marks[rows,-1,None]
            positive = ((begin <= left) & (left <= end)) | ((begin <= right) & (right <= end))
            yes, no = (mass*positive).sum(1), (mass*~positive).sum(1)
            total = yes+no
            yes, no = yes/total, no/total
            growth = torch.where(last[rows] < clock, yes-previous[:n], 0.).max()
            max_increase = max(max_increase, float(growth))
            previous = yes
            offered, done = last[rows] == clock, q[rows] == clock
            admission[rows[offered]] = yes[offered]
            hit[rows[done]], miss[rows[done]] = yes[done], no[done]
    require(max_increase < 1e-11 and torch.isfinite(admission).all() and (hit <= admission+1e-11).all()
            and ((hit+miss-1).abs() < 1e-11).all(), "Invalid admission or final probability")
    require(calls == int((q-S.FIRST+1).sum())
            and states == sum(math.comb(int(t)-A.R+1, 3) for t in q), "Incomplete state coverage")
    return dict(admission=admission.numpy(), hit=hit.numpy(), miss=miss.numpy()), dict(
        seconds=perf_counter()-start, pre_deletion_states=states, direct_logit_checks=calls,
        max_mass_error=max_mass_error, max_post_offer_increase=max_increase,
        max_logit_error=max_logit_error, world_model_calls=0)


def group_probabilities(p, q, k):
    """IID draws conditional on an individual history, seed and policy snapshot."""
    p, q = np.asarray(p, dtype=float), np.asarray(q, dtype=float)
    require(p.shape == q.shape and (p >= 0).all() and (q >= 0).all() and k >= 2
            and np.allclose(p+q, 1, atol=1e-12, rtol=0), "Invalid event probability")
    all_hit, zero = p**k, q**k
    mixed = sum(math.comb(k,j)*p**j*q**(k-j) for j in range(1,k))
    require(np.allclose(zero+all_hit+mixed, 1., atol=1e-11, rtol=0), "Incomplete binomial mass")
    return {"none":zero, "all":all_hit, "constant":zero+all_hit, "mixed":mixed}


def metrics(row):
    admission, p, q = (np.asarray(row[key]) for key in ("admission", "hit", "miss"))
    result = dict(admission=admission, hit=p, miss=q, hit_zero=(p == 0).astype(float),
                  miss_zero=(q == 0).astype(float), hit_tiny=(p < 1e-6).astype(float))
    if (admission > 0).all():
        result["given_admission"] = p/admission
    for k in K_VALUES:
        result.update({f"{name}_{k}":data for name,data in group_probabilities(p,q,k).items()})
    return result


def summarize(x, groups, draws):
    require(x.shape == (len(S.SEEDS),96) and np.isfinite(x).all(), "Nonfinite or unpaired metrics")
    family = x[:,groups].mean((0,2))
    lo, hi = np.quantile(family[draws].mean(1), [.025,.975])
    return dict(mean=float(family.mean()), ci=[float(lo),float(hi)], by_seed=x.mean(1).tolist(),
                quantiles=np.quantile(x,[0,.1,.5,.9,1]).tolist(), sd=float(x.std()))


def report_version(cells, ref, draws):
    names = np.array(ref["families"])
    ids = np.stack([np.flatnonzero(names == name) for name in sorted(set(names))])
    require(ids.shape == (32,3) and draws.shape[1] == len(ids), "Incomplete family groups")
    values, report = {}, {}
    for stage in SNAPSHOTS:
        rows = [cells[seed][stage] for seed in S.SEEDS]
        values[stage] = metrics({k:np.stack([r[k] for r in rows]) for k in ("hit","miss","admission")})
        report[stage] = {key:summarize(x, ids, draws) for key,x in values[stage].items()}
    report["final_minus_initial"] = {
        key:summarize(x-values["initial"][key], ids, draws)
        for key,x in values["final"].items() if key in values["initial"]}
    return dict(metrics=report, episodes=ref["ids"], families=ref["families"], by_seed=cells)


def text_report(result):
    def pct(x):
        return f"{100*x:.6g}"

    def interval(row):
        low, high = row["ci"]
        return f"{pct(row['mean'])} [{pct(low)}, {pct(high)}]"

    lines = ["# Would sampled paths retain the marker?", "",
             "This is an exact calculation for fresh independent draws under two frozen CPU cold4 selector snapshots. "
             "It uses 96 development histories per rendering, three fitted seeds, and no world-model forecasts. "
             "The 16-path rows change only the number of hypothetical draws. Training used four paths.", "",
             "## One sampled path", "",
             "Percentages with 95% intervals over families. Conditional survival is averaged across example-level "
             "ratios. A dash means an admission probability was numerically zero.", "",
             "| Data | Snapshot | Admitted | Final hit | Final given admission | Hit probability below 10⁻⁶ | Numerical zero |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for v, cell in result["results"].items():
        for stage in SNAPSHOTS:
            row = cell["metrics"][stage]
            conditional = interval(row["given_admission"]) if "given_admission" in row else "—"
            lines.append(f"| {v} | {stage} | {interval(row['admission'])} | {interval(row['hit'])} | "
                         f"{conditional} | {pct(row['hit_tiny']['mean'])} | {pct(row['hit_zero']['mean'])} |")
    lines += ["", "## Does a group of paths contain both hits and misses?", "",
              "For a given example and snapshot let p be its final marker hit probability. "
              "The probabilities for no hits, all hits and mixed status are (1−p)ᴷ, pᴷ and their remaining mass. "
              "The first two events together give constant status. Compute these probabilities before averaging. "
              "The table gives percentages. Brackets show 95% intervals for the mixed event.", "",
              "| Data | Snapshot | Paths | No hits | All hits | Constant status | Mixed status |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for v, cell in result["results"].items():
        for k in K_VALUES:
            for stage in SNAPSHOTS:
                row = cell["metrics"][stage]
                values = [pct(row[f"{key}_{k}"]["mean"]) for key in ("none","all","constant")]
                lines.append(f"| {v} | {stage} | {k} | " + " | ".join(values) +
                             f" | {interval(row[f'mixed_{k}'])} |")
    lines += ["", "## Snapshot changes", "",
              "Final minus initial, in percentage points. The JSON includes paired intervals, seed means, "
              "episode-level probabilities and quantiles across the 288 episode and seed combinations.", "",
              "| Data | Single-path hit | No hits in four | Mixed status in four | Mixed status in sixteen |",
              "|---|---:|---:|---:|---:|"]
    for v, cell in result["results"].items():
        row = cell["metrics"]["final_minus_initial"]
        lines.append(f"| {v} | " + " | ".join(interval(row[k]) for k in ("hit","none_4","mixed_4","mixed_16")) + " |")
    lines += ["", "Admission means at least one of the three consecutive display frames survived its first write. "
              "At the last offer, the historical memory must still contain a marked frame if any entered. "
              "Final hit requires at least one of those frames at the last prediction. Numerical zeros are finite-precision results.", "",
              "A batch with no final hit can still produce a gradient. Other retained frames and earlier forecast errors may differ. "
              "Mixed marker status does not ensure different useful prediction losses. These probabilities do not measure the draws "
              "made by the optimizer, greedy deployment, or whether the reader uses the marker.", "",
              "Intervals condition on the three fitted policies. Each of 20,000 paired bootstrap draws resamples the 32 families "
              "with all three siblings and all seeds grouped. The policy-only calculation enumerates pair states in double precision "
              "after fitting. It checks probability mass, direct logits, original greedy traces and marker alignment.", "",
              "[Predeclared analysis](exposure_plan.md) · [Numerical results](exposure.json)", ""]
    return "\n".join(lines)


def analyze():
    verified = verify_fits(local.CACHE)
    checks = {}
    packs = S.completed(("cold4",), checks)
    for (v,seed), (fit,_) in verified.items():
        require(fit == packs[v,"cold4",seed]["fit"], "Saved checkpoint and score receipts disagree")
    draws = np.random.default_rng(S.BOOT).integers(32, size=(S.DRAWS,32))
    results, provenance = {}, {}
    for v in S.VERSIONS:
        ref = S.reference(v, checks)
        root = local.WORK / R.T.SOURCE / v
        path = root / "validation.pt"
        require(A.sha(path) == ref["development"]["input_sha256"]
                and json.loads((root/"groups.json").read_text()) == ref["families"], "Changed input order")
        d = {k:x for k,x in A.load(path, "cpu").items() if k in R.Z.INPUTS}
        require(d["q"].tolist() == ref["q"], "Changed episode clocks")
        double = {k:x.double() if x.is_floating_point() else x for k,x in d.items()}
        cells, provenance[v] = {}, {}
        for seed in S.SEEDS:
            pack = packs[v,"cold4",seed]
            S.events(pack, ref, seed)
            fit, models = verified[v,seed]
            checked = greedy_check(models["final"], d, pack["scores"]["retained"])
            require(checked == ref["development"]["queries"], "Missing greedy decisions")
            provenance[v][seed] = dict(initial=fit["signature"]["initial"], final=fit["checkpoint"],
                                       greedy_steps=checked, observations=ref["development"]["input_sha256"])
            cells[seed] = {}
            for stage in SNAPSHOTS:
                values, audit = occupancy(models[stage].double(), double, ref["markers"])
                cells[seed][stage] = dict(**{k:x.tolist() for k,x in values.items()}, audit=audit)
                print(v, seed, stage, audit, flush=True)
        results[v] = report_version(cells, ref, draws)
    for path in (Path(__file__),Path(S.__file__),S.OUT/"exposure_plan.md"):
        checks[str(path.resolve().relative_to(R.ROOT))] = A.sha(path)
    return dict(results=results, source=checks, checkpoints=provenance, bootstrap_seed=S.BOOT,
                draws=S.DRAWS, torch=str(torch.__version__), numpy=np.__version__, quantile_levels=[0,.1,.5,.9,1],
                fit_paths=4, hypothetical_paths=16, seeds=list(S.SEEDS), world_model_calls=0)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    result = analyze()
    report = text_report(result)
    (S.OUT/"exposure.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    (S.OUT/"exposure.md").write_text(report)
    print(report)
