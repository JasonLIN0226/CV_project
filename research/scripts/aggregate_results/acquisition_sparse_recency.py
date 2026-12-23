"""Explore causal latest-frame reservation with frozen PaFu students on v5c."""
import argparse
import json
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from scripts.aggregate_results import acquisition_sparse_baselines as B


A, P, C, G = B.A, B.P, B.C, B.G
require = C.require
VERSION = "v5c"
PLAN = G.OUT / "recency_plan.md"
CASES = ("dynamic192", "native", "static192")
MODIFIED = {"pafu_write": "write_latest", "pafu_rescore": "rescore_latest"}
COMMON = ("warm4", "cold4", "mixed_mixed_imitate", "cold_mixed_imitate")
LABEL = dict(B.LABELS, write_latest="Write once + latest", rescore_latest="Rescore + latest",
             mixed_mixed_imitate="Supervised start, full-prefix imitation",
             cold_mixed_imitate="Random start, full-prefix imitation")
RATES = ("zero", "one", "two")


def observations(d, row):
    p = d["p"][row].numpy()
    a = d["actions"][row].numpy()
    for t in range(int(d["q"][row]) + 1):
        yield p[t].copy(), a[t-1].copy() if t else np.zeros_like(a[0])


def stream(observed, name, head, reserve):
    """Consume projected frames and carry raw incoming actions only for the reader."""
    require(name in MODIFIED and not head.training, "Expected frozen salience head")
    recent, slots = deque(), []
    for t, (p, action) in enumerate(observed):
        recent.append((t, p, action))
        if len(recent) <= A.R:
            continue
        k, frame, incoming = recent.popleft()
        written = None
        if name == "pafu_write":
            block = SimpleNamespace(p=np.stack([frame, *(x[1] for x in recent)]))
            x = P.O.pafu.write_features(block, 0)
            written = np.float32(head(torch.from_numpy(x)[None]).item())
            require(np.isfinite(written), "Invalid write score")
        slots.append((k, frame, incoming, written))
        if len(slots) == 3:
            if name == "pafu_write":
                scores = [s[3] for s in slots]
            else:
                x = P.O.pafu_repo.make_student_inputs(
                    np.stack([s[1] for s in slots]), np.stack([s[1] for s in recent]),
                    [s[0] for s in slots], [s[0] for s in recent], t)
                scores = head(torch.from_numpy(x.copy())).softmax(-1).tolist()
                require(np.isfinite(scores).all(), "Invalid rescore distribution")
            allowed = range(2 if reserve else 3)
            slots.pop(min(allowed, key=lambda j: (scores[j], slots[j][0])))
        yield tuple(slots)


def legal(before, after, arrival, reserve):
    pool = before + (arrival,)
    if len(pool) <= 2:
        return after == pool
    if len(after) != 2 or after[0] >= after[1] or any(i not in pool for i in after):
        return False
    return not reserve or (after[0] in before and after[1] == arrival)


def select(d, name, head, reserve):
    kept, slots = [], []
    clocks = int((d["q"] - A.R + 1).sum())
    n = len(d["q"])
    require(int(d["q"].min()) >= A.R + 1, "Expected two filled slots")
    seen = 0
    for row, q in enumerate(d["q"].tolist()):
        prev = ()
        for k, state in enumerate(stream(observations(d, row), name, head, reserve)):
            pair = tuple(s[0] for s in state)
            require(legal(prev, pair, k, reserve), "Illegal transition or retrieval")
            prev = pair
            seen += 1
        kept.append(prev)
        slots.append([np.concatenate((p, a, np.asarray([(q-t)/64], np.float32))) for t,p,a,_ in state])
    require(seen == clocks, "Missing arrivals")
    idx = torch.tensor(kept)
    memory = torch.from_numpy(np.stack(slots))
    reconstructed = A.slots(d, torch.arange(n), d["q"], idx, torch.ones_like(idx, dtype=torch.bool))
    require(torch.equal(memory, reconstructed), "Carried observations, actions or ages changed")
    overflows = seen - 2*n
    write = name == "pafu_write"
    work = dict(arrivals=seen, overflows=overflows, head_calls=seen if write else overflows,
                scored_rows=seen if write else 3*overflows, persistent_score_bytes=8 if write else 0)
    return idx, memory, work


def evaluate(d, world, basis, truth, heads, archived, controls, marks):
    q = d["q"]
    n = len(q)
    require(set(d) == {"p", "q", "actions"} and marks.shape == (n,3), "Invalid replay inputs")
    ctx = A.context(d, torch.arange(n), q)
    base = world[0](ctx)
    result = {}

    def score(idx, memory):
        mask = torch.ones_like(idx, dtype=torch.bool)
        coeff = base + world[1](ctx, memory, mask)
        errors = (coeff @ basis["basis"].T + basis["offset"] - truth).square().mean(-1)
        require(errors.shape == (n,2) and torch.isfinite(errors).all(), "Invalid MSE")
        counts = (idx[:,:,None] == marks[:,None]).any(2).sum(1)
        return dict(kept=idx.tolist(), count=counts.tolist(), horizon=errors.tolist())

    for name in (*MODIFIED, *controls):
        ref = archived[name]
        if name in MODIFIED:
            head, tag, _ = heads[name]
            require(tag == ref["selector"], "PaFu weight mismatch")
            idx, memory, work = select(d, name, head, False)
            require(idx.tolist() == ref["kept"], f"Original {name} differs from archived selector")
            new_idx, new_memory, new_work = select(d, name, head, True)
            require(work == new_work and torch.equal(new_idx[:,1], q-A.R), "Reservation or workload mismatch")
            result[MODIFIED[name]] = dict(score(new_idx, new_memory), work=new_work, selector=tag)
        else:
            idx = torch.tensor(ref["kept"])
            memory = A.slots(d, torch.arange(n), q, idx, torch.ones_like(idx, dtype=torch.bool))
        measured = score(idx, memory)
        C.close(torch.tensor(measured["horizon"]), torch.tensor(ref["horizon"]), name)
        require([int(i > 0) for i in measured["count"]] == ref["hit"], "Marker receipt mismatch")
        result[name] = dict(measured, selector=ref["selector"])
    return result


def summarize(raw, controls):
    measures = {}
    for key in raw[0]:
        h = np.array([entry[key]["horizon"] for entry in raw])
        count = np.array([entry[key]["count"] for entry in raw])
        require(h.shape == (3,96,2) and count.shape == (3,96) and np.isin(count,[0,1,2]).all(),
                "Unpaired observations")
        measures[key] = dict(h6=h[:,:,0], h12=h[:,:,1], mse=h.mean(2),
                             **{k:(count == j).astype(float) for j,k in enumerate(RATES)})
    means = {n:{k:G.paired(x) for k,x in metric.items()} for n,metric in measures.items()}
    differences = {new:{ref:B.contrast(measures[new], measures[ref]) for ref in (old, *controls)}
                   for old,new in MODIFIED.items()}
    return dict(means=means, differences=differences)


def render(report):
    lines = ["# Reserving the latest eligible frame in PushT", "",
             "An exploratory deployment change to two frozen PaFu-KV adaptations, prompted by "
             "[slot replacements](slots_paired.md). Each modified policy always keeps the frame just outside "
             "the four-frame window. Salience chooses between the two prior residents. Every decision is "
             "irreversible. Neither policy sees marker labels, episode identity, actions or future frames. "
             "The original and modified policies share the same weights. No model was refit.", "",
             "All rows use the same frozen A6 reader with two historical slots. The endpoint is the mean "
             "standardized forecast MSE at +6 and +12 after the last decision. The rate columns count how "
             "many of the two stored frames show the marker. Scores cover every episode, including those "
             "that never retained a marker. See the [design](recency_plan.md).", ""]
    for key, block in report["cases"].items():
        means, differences = block["means"], block["differences"]
        lines += ["## "+B.SCENES[key], "",
                  "| Policy | +6 | +12 | Mean MSE | Zero | One | Two |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for name, row in means.items():
            numbers = [f"{row[k]['mean']:.5f}" for k in ("h6","h12","mse")]
            numbers += [f"{100*row[k]['mean']:.1f}%" for k in RATES]
            lines.append(f"| {LABEL[name]} | "+" | ".join(numbers)+" |")
        lines += ["", "Negative differences favor the modified policy. Each bracket gives a paired 95% interval.", "",
                  "| Modified policy | Comparator | Mean MSE difference | +6 | +12 |",
                  "|---|---|---:|---:|---:|"]
        for new, comparisons in differences.items():
            for ref, row in comparisons.items():
                numbers = [B.interval(row[k]) for k in ("mse","h6","h12")]
                lines.append(f"| {LABEL[new]} | {LABEL[ref]} | "+" | ".join(numbers)+" |")
        lines += ["", "Change in percentage points relative to the corresponding original policy", "",
                  "| Modified policy | Zero | One | Two |", "|---|---:|---:|---:|"]
        for old,new in MODIFIED.items():
            numbers = [B.interval(differences[new][old][k],100) for k in RATES]
            lines.append(f"| {LABEL[new]} | "+" | ".join(numbers)+" |")
        lines.append("")
    lines += ["## Deployment checks", "",
              "Every original PaFu terminal pair matched its archive. All forecasts used the carried "
              "observations, incoming actions and ages for the two PaFu slots. Each modified update retained "
              "the arrival and either the previous winner or the previous arrival. We checked every transition. "
              "The second slot is never filled by looking up a discarded observation.", "",
              "| Condition | Write-once calls | Rescore calls | Rescore rows |",
              "|---|---:|---:|---:|"]
    for key, case in report["cases"].items():
        w = case["raw"][0]["write_latest"]["work"]
        r = case["raw"][0]["rescore_latest"]["work"]
        lines.append(f"| {B.SCENES[key]} | {w['head_calls']:,} | {r['head_calls']:,} | {r['scored_rows']:,} |")
    lines += ["", "Work is per fitted policy across all 96 histories, identical to each original variant. "
              "Write-once evaluates one row per arrival and keeps two extra float32 scores (8 bytes). "
              "Rescoring evaluates all three candidates at every overflow, including the reserved one, "
              "with no persistent scores. These counts exclude the common world model and offline audits. "
              "The comparison matches the frame budget. Sparse and imitation policies have different inputs, "
              "training procedures and computation.", "",
              "We average three v5c siblings and three fitted seeds within each of the 32 development families. "
              "Intervals use 20,000 paired family bootstrap draws with seed 65433, conditional on these fits "
              "and without multiplicity adjustment. These reused histories measure forecast quality. "
              "Generalization to new families and physical task success remain open.", ""]
    return "\n".join(lines)


@torch.inference_mode()
def run(stage):
    torch.set_num_threads(1)
    suffix = "_paired" if stage == "paired" else ""
    source = G.OUT / f"baselines{suffix}.json"
    original = G.read(source)
    require(original["stage"] == stage and original["seeds"] == list(G.SEEDS)
            and original["arms"] == list(B.STAGES[stage])
            and all(G.sha(G.ROOT/p) == h for p,h in original["code"].items())
            and all(G.sha(G.RUNS/p) == h for p,h in original["sources"].items()), "Stale baseline report")
    controls = COMMON + (("mixed16",) if stage == "all" else ())
    prior = original["data"][VERSION]
    verified = B.frozen_grid(stage)
    packet = verified[VERSION,"cold4",17][0]
    require(packet["families"] == prior["families"] and len(prior["raw"]) == 3, "Family alignment")
    assets = [G.read(G.OUT/f"{name}.json") for name in ("hold_replay","hold_encode","changes_replay")]
    streams, marks, val, basis = B.inputs(VERSION, packet, *assets, {})
    raw = {case:[] for case in CASES}
    for j,s in enumerate(G.SEEDS):
        nets, heads = B.policies(VERSION, s, B.STAGES[stage], verified, {})
        world = C.world(VERSION, s, verified[VERSION,"cold4",s][0])
        for case in CASES:
            archived = prior["raw"][j][case]
            require(all(nets[name][1] == archived[name]["selector"] for name in controls), "Comparator mismatch")
            row = evaluate(streams[case][0], world, basis, val["target"], heads, archived, controls, marks)
            raw[case].append(row)
            print("Checked", s, case, flush=True)
    report = dict(stage=stage, seeds=list(G.SEEDS), version=VERSION, families=prior["families"],
                  source=G.sha(source), script=G.sha(Path(__file__)), plan=G.sha(PLAN),
                  bootstrap=65433, draws=20000, cases={})
    for case, rows in raw.items():
        report["cases"][case] = dict(raw=rows, **summarize(rows, controls))
    text = render(report)
    G.save(G.OUT/f"recency{suffix}.json", json.dumps(report, allow_nan=False))
    G.save(G.OUT/f"recency{suffix}.md", text)
    print(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("paired","all"), default="all")
    run(parser.parse_args().stage)
