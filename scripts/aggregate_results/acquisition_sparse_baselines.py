"""Frozen PushT learned controls on native, stationary and changing-delay histories."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from scripts.aggregate_results import acquisition_sparse_changes as D
from scripts.train_scorer import acquisition_learned_pafu as P
from scripts.train_scorer import acquisition_learned_targets as T


H, G, C, S, A = D.H, D.G, D.C, D.S, D.A
LEARNED = G.RUNS / "acquisition_learned_20261213"
PLAN = G.OUT / "baselines_plan.md"
STAGES = {"cpu":("cold4",), "paired":("cold4","warm4"), "all":(*G.ARMS,"warm4")}
SCENES = {"native":"Native", "static64":"Stationary +64", "static192":"Stationary +192",
          "dynamic64":"Changing +64", "dynamic192":"Changing +192"}
LABELS = dict(D.NAMES, cold_DP="Random, exact DP terminal", cold_mixed_DP="Random, exact DP mixed",
              cold_terminal_imitate="Random, imitation terminal", cold_mixed_imitate="Random, imitation mixed",
              mixed_terminal_imitate="Mixed start, imitation terminal", mixed_mixed_imitate="Mixed start, imitation mixed",
              terminal_terminal_imitate="Terminal start, imitation terminal",
              terminal_mixed_imitate="Terminal start, imitation mixed", pafu_write="PaFu-KV write once",
              pafu_rescore="PaFu-KV rescore", mixed_mixed_DP="Mixed start, exact DP mixed")
TARGET_ONLY = (("cold_mixed_DP","cold_mixed_imitate"), ("mixed_mixed_DP","mixed_mixed_imitate"))
require = C.require


def frozen_grid(stage):
    names = STAGES[stage]
    checked = C.complete(tuple(n for n in names if n != "warm4"))
    if "warm4" in names:
        for v in G.NAMES:
            for s in G.SEEDS:
                checked[v,"warm4",s] = C.receipt(v,"warm4",s)
    return checked


def records(v, s, names, checked, sources):
    """Verify scores, initialization, teacher metadata and the nine target/attention controls."""
    packet = checked[v,"cold4",s][0]
    cross = S.load(G.RUNS/C.CLOCKS/v/f"crossover_{s}.json", sources)
    old = cross["fit"]
    origin = old["signature"]
    reference = packet["fit"]["signature"]
    stamp = hashlib.sha256((json.dumps(old, allow_nan=False)+"\n").encode()).hexdigest()
    starts = {a:old["arms"][a+"_B0"]["sha256"] for a in ("mixed","terminal")}
    starts["cold"] = reference["initial"]
    order = packet["fit"]["train"]["order"]
    require(cross["development"] == packet["development"] and cross["families"] == packet["families"]
            and origin["origin"]["reader.pt"] == reference["world"]
            and origin["train"] == reference["train"], "A6 crossover alignment")
    for start in ("cold","mixed"):
        key = start+"_mixed_sampled"
        folder, stem = H.OLD[key]
        item = S.load(G.RUNS/folder/v/f"{stem}_{s}.json",sources)
        fit = item["fit"]
        sig = fit["signature"]
        require((sig["version"], sig["seed"], sig["selector"]) == (v,s,G.SEEDS[s])
                and sig["crossover"] == stamp and sig["world"] == origin["origin"]
                and sig["train"] == reference["train"]["input_sha256"] and sig["basis"] == reference["basis"]
                and fit["arms"][key]["initial_sha256"] == starts[start] and fit["order_sha256"] == order
                and item["development"] == packet["development"] and item["families"] == packet["families"],
                "Sampled-table controls differ")
    for name in names:
        item, hashes = checked[v,name,s]
        sources.update({k.removeprefix("runs/"):digest for k,digest in hashes.items()})
        fit = item["fit"]
        sig = fit["signature"]
        start = "cold" if name.startswith("cold") else "mixed"
        require(item["development"] == packet["development"] and item["families"] == packet["families"]
                and all(sig[k] == reference[k] for k in ("seed","actor","version","basis","world","train"))
                and fit["train"]["order"] == order and sig["initial"] == starts[start], "Sparse controls differ")
    result = {}
    for source, keys in (("targets", T.ARMS), ("pafu", P.ARMS)):
        run = S.load(LEARNED/v/f"{source}_{s}.json", sources)
        fit = run["fit"]
        sig = fit["signature"]
        require((sig["version"],sig["arm"],sig["seed"],sig["selector"]) == (v,source,s,G.SEEDS[s])
                and sig["crossover"] == stamp and sig["protocol"] == G.sha(LEARNED/"protocol.md")
                and sig["torch"] == origin["torch"] and sig["world"] == origin["origin"]
                and sig["basis"] == reference["basis"] and sig["train"] == reference["train"]["input_sha256"]
                and all(G.sha(G.ROOT/path) == checksum for path,checksum in sig["code"].items()),
                f"Learned {v}/{s}/{source} fit mismatch")
        require(run["development"] == packet["development"] and run["families"] == packet["families"]
                and set(fit["arms"]) == set(run["scores"]) == set(keys), "Unpaired learned cells")
        if source == "targets":
            require(sig["device"] == origin["gpu"] == "NVIDIA H200" and fit["order_sha256"] == order
                    and fit["observed"]["pairs"] == fit["imitation"]["pairs"] == old["training_tables"]["pairs"]
                    and fit["observed"]["queries"] == fit["imitation"]["full_reference_calls"]
                    == origin["train"]["queries"], "Target schedules differ")
        else:
            require(sig["device"] == "cpu" and fit["teacher"]["updates"] == 5400
                    and fit["teacher"]["frames"]["split"] == "train"
                    and fit["teacher"]["frames"]["train"] == sig["train"]
                    and fit["teacher"]["frames"]["basis"] == sig["basis"], "Unexpected PaFu-KV supervision")
        for key in keys:
            info, score = fit["arms"][key], run["scores"][key]
            if source == "targets":
                require(info["initial_sha256"] == starts[key.split("_")[0]] and info["updates"] == 1350
                        and info["actual_mac"] == old["arms"]["mixed_mixed_DP"]["actual_mac"],
                        "DP starting weights or schedule changed")
            else:
                require((info["updates"],info["score_bytes"]) == ((1000,8) if key == "pafu_write" else (100,0)),
                        "Unexpected PaFu-KV student")
            np.testing.assert_allclose(score["mixed"], np.mean([score["terminal"],score["early"]], axis=0),
                                       atol=1e-6, rtol=1e-6)
            result[key] = (info,score)
    return result


def policies(v, s, names, checked, sources):
    expected = records(v,s,names,checked,sources)
    nets = dict(H.policies(v,s,tuple(k for k in names if k != "warm4"),checked))
    if "warm4" in names:
        pack = checked[v,"warm4",s][0]
        tag = pack["fit"]["checkpoint"]
        net = A.F.R.Scorer()
        net.load_state_dict(C.verified(C.CACHE/f"warm4_{v}_{s}.pt",tag))
        nets["warm4"] = net.eval().requires_grad_(False),tag,pack["scores"]
    heads = {}
    for key, (meta, score) in expected.items():
        if key in nets:
            require(key == "cold_mixed_DP" and nets[key][1] == meta["sha256"]
                    and nets[key][2] == score, "Duplicate control disagrees")
            continue
        if key == "pafu_write":
            net = P.O.pafu.SalienceHead(3*A.RANK)
        elif key == "pafu_rescore":
            net = P.O.pafu_repo.SalienceStudent(5*A.RANK+1)
        else:
            net = A.F.R.Scorer()
        tag = meta["sha256"]
        net.load_state_dict(C.verified(C.CACHE/"weights"/v/str(s)/(key+".pt"),tag))
        target = heads if key in P.ARMS else nets
        target[key] = net.eval().requires_grad_(False),tag,score
    combined = dict(nets,**heads)
    require(set(combined) == set(H.OLD)|set(names)|set(P.ARMS)|set(T.ARMS), "Incomplete selector panel")
    for key,(net,_,_) in combined.items():
        require(not net.training and all(not x.requires_grad and torch.isfinite(x).all() for x in net.parameters()),
                f"Invalid model {key}")
        if key in expected:
            require(A.count(net) == expected[key][0]["parameters"], "Wrong parameter count")
    return nets, heads


def learned_score(d, world, basis, truth, views, marks, name, head, check):
    """Use the original PaFu-KV student and deployment rule, followed by A6 decoding."""
    method = P.ARMS[name]
    selected = method.select(head,views,"cpu") if name == "pafu_write" else method.select(head,views)
    if check:
        replay = [P.replay(name,head,episode)[-1] for episode in views]
        require(replay == selected, f"Greedy implementation mismatch for {name}")
    idx = torch.as_tensor(selected, dtype=torch.long)
    q, rows = d["q"], torch.arange(len(views))
    require(idx.shape == (len(q),2) and ((idx[:,0] >= 0) & (idx[:,0] < idx[:,1])
            & (idx[:,1] <= q-A.R)).all(), f"Invalid chronological pair for {name}")
    ctx = A.context(d, rows, q)
    mask = torch.ones_like(idx, dtype=torch.bool)
    memory = A.slots(d, rows, q, idx, mask)
    forecast = world[0](ctx) + world[1](ctx,memory,mask)
    full = forecast @ basis["basis"].T + basis["offset"]
    mse = (full-truth).square().mean(-1)
    require(mse.shape == (len(q),2) and torch.isfinite(mse).all(), "Invalid observed-future scores")
    return dict(kept=idx.tolist(), hit=(idx[:,:,None] == marks[:,None,:]).any(2).any(1).int().tolist(),
                horizon=mse.tolist(), loss=mse.mean(-1).tolist())


def check_native(name, measured, expected):
    a, b = np.asarray(measured["kept"]), np.asarray(expected["kept"])
    require(a.shape == b.shape == (96,2), f"Invalid native pair dimensions for {name}")
    same = a == b
    require(same.all(),
            f"Native {name} final pairs changed on rows {np.flatnonzero(~same.all(1)).tolist()}")
    return C.close(torch.as_tensor(measured["loss"]), torch.as_tensor(expected["terminal"]), name)


def evaluate(streams, world, basis, val, models, marks):
    nets, heads = models
    raw = {}
    for key,(d,delay) in streams.items():
        require(set(d) == {"p","q","actions"}, "Unexpected selector input")
        rows = H.score(d,*world,basis,val["target"],nets,marks,delay)
        views = P.views(d)
        for name,(head,_,_) in heads.items():
            rows[name] = learned_score(d,world,basis,val["target"],views,marks,name,head,key == "native")
        for name,(_,tag,ref) in {**nets,**heads}.items():
            row = rows[name]
            row["selector"] = tag
            if key == "native":
                row["max_mean_error"] = check_native(name,row,ref)
        for name,row in rows.items():
            require(np.shape(row["horizon"]) == (96,2), "Missing terminal horizons")
            np.testing.assert_allclose(np.mean(row["horizon"],1),row["loss"],atol=2e-6,rtol=1e-6)
            if name != "recent":
                correct = (torch.tensor(row["kept"])[:,:,None] == marks[:,None]).any(2).any(1).int()
                require(correct.tolist() == row["hit"], "Marker score changed")
            if delay and name in ("recent","fifo","oracle_original_age"):
                np.testing.assert_allclose(row["horizon"],raw["native"][name]["horizon"],rtol=0,atol=1e-6)
            if key.startswith("dynamic") and name == "oracle":
                np.testing.assert_allclose(row["horizon"],raw[f"static{delay}"][name]["horizon"],rtol=0,atol=1e-6)
        raw[key] = rows
    return raw


def inputs(v, packet, hold, enc, changes, sources):
    ref = S.reference(v,sources)
    val,_,basis = C.inputs(v,packet)
    require(ref["families"] == packet["families"] and ref["q"] == val["q"].tolist()
            and ref["development"] == packet["development"], "Development grid changed")
    marks = torch.tensor(ref["markers"])
    streams = {}
    for mode,replay in (("static",hold),("dynamic",changes)):
        if mode == "dynamic" and v != D.V:
            continue
        m = replay["versions"][v]
        require(m["ids"] == ref["ids"] and m["query"] == ref["q"] and m["marker"] == ref["markers"]
                and packet["development"]["input_sha256"] == m["validation_sha256"]
                and int(m["insert_after"]) >= int(marks.max()), "Replay history mismatch")
        if mode == "static":
            require(m["new_rgb_sha256"] == enc[v]["input_sha256"], "Incorrect stationary frame package")
            extra = H.project(v,basis,enc[v])
            streams["native"] = H.extend(val,m,0,extra),0
        else:
            extra,checks = D.features(m,packet["fit"]["signature"]["basis"])
            sources.update(checks)
        for gap in H.DELAY[1:]:
            stream = H.extend(val,m,gap,extra)
            if mode == "dynamic":
                fixed = streams[f"static{gap}"][0]
                require(torch.equal(fixed["actions"],stream["actions"]) and torch.equal(fixed["q"],stream["q"]),
                        "Changed command sequence")
            streams[f"{mode}{gap}"] = stream,gap
    return streams, marks, val, basis


def matched(arm):
    return "cold_mixed_imitate" if arm.startswith("cold") else "mixed_mixed_imitate"


def measures(records, condition, name):
    entries = [item[condition][name] for item in records]
    values = np.array([s["horizon"] for s in entries])
    require(values.shape == (3,96,2) and np.isfinite(values).all(), "Unbalanced horizon records")
    out = dict(mse=values.mean(2), h6=values[:,:,0], h12=values[:,:,1])
    if name != "recent":
        out["hit"] = np.array([s["hit"] for s in entries], dtype=float)
    return out


def contrast(a,b):
    return {k:G.paired(x-b[k]) for k,x in a.items() if k in b}


def summarize(raw, arms):
    data = {}
    for condition,methods in raw[0].items():
        data[condition] = {name:measures(raw,condition,name) for name in methods}
    out = {}
    for condition,cell in data.items():
        total = {name:{k:G.paired(v) for k,v in obs.items()} for name,obs in cell.items()}
        vs = {}
        for key in arms:
            vs[key] = {name:contrast(cell[key],record) for name,record in cell.items() if name != key}
        for exact,imitate in TARGET_ONLY:
            vs[exact] = {imitate:contrast(cell[exact], cell[imitate])}
        changes = {}
        if condition != "native":
            bases = ["native"]
            if condition.startswith("dynamic"):
                bases.append(condition.replace("dynamic","static"))
            for base in bases:
                changes[base] = {name:contrast(obs,data[base][name]) for name,obs in cell.items()}
        out[condition] = dict(means=total, differences=vs, changes=changes)
    return out


def interval(x,scale=1.):
    digits = 1 if scale == 100 else 5
    return (f"{scale*x['mean']:+.{digits}f} "
            f"[{scale*x['ci'][0]:+.{digits}f}, {scale*x['ci'][1]:+.{digits}f}]")


def render(result):
    arms = result["arms"]
    lines = ["# Learned PushT memory controls under longer delays", "",
             "[Design](baselines_plan.md) · [Original controls](../acquisition_learned_20261213/protocol.md) · "
             "[Stationary replay](hold_plan.md) · [Changing distractors](changes_plan.md)", "",
             "All policies use the same frozen A6 forecast model for each fitted pair. MSE is measured at the "
             "last query across 5,120 standardized features. The mean gives equal weight to +6 and +12. A hit "
             "means either historical slot contains one of the three original marker frames.", "",
             "Mixed training gives half the weight to the final query and splits the remainder equally across "
             "earlier queries. Terminal training uses only the last query.", "",
             "## Primary comparison on distractors with 192 changing decisions", "",
             "Each row subtracts the second policy from the first. Negative MSE favors the first. Positive hit "
             "differences favor the first in percentage points. Intervals are paired 95% estimates.", "",
             "| First | Second | Mean MSE | +6 | +12 | Hit, pp |", "|---|---|---:|---:|---:|---:|"]
    pairs = [(a,matched(a)) for a in arms] + list(TARGET_ONLY)
    focal = result["data"][D.V]["summary"]["dynamic192"]["differences"]
    for a,b in pairs+[(a,b) for a in arms for b in P.ARMS]:
        row = focal[a][b]
        parts = [interval(row[k]) for k in ("mse","h6","h12")]+[interval(row["hit"],100)]
        lines.append(f"| {LABELS[a]} | {LABELS[b]} | " + " | ".join(parts)+" |")
    lines += ["", "Random and mixed starts are matched by the initial weight hash within each imitation contrast. "
              "The mixed start had already seen observed-future supervision. Only the two exact DP versus mixed "
              "imitation rows isolate the supervision target. The sparse comparisons also vary the gradient estimator. "
              "CPU sparse training additionally differs in hardware from H200 DP. All deployments here use CPU.", "",
              "Imitation matches the full-prefix forecast under the shared router and exact DP. It tests the L2M-style "
              "output target without native feature matching. The two PaFu-KV adaptations use visual salience heads "
              "trained by a separate attention teacher. They differ in inputs, capacity and training cost. Write-once "
              "retains two extra scores, while rescoring uses ages. The common router also reads causal actions.", ""]
    for v,version in result["data"].items():
        lines += ["## "+G.NAMES[v],"", "### Matched-start differences in terminal mean MSE","",
                  "| First | Second | "+" | ".join(SCENES[c] for c in version["summary"])+" |",
                  "|---|---|"+"---:|"*len(version["summary"])]
        for a,b in pairs:
            lines.append(f"| {LABELS[a]} | {LABELS[b]} | " + " | ".join(
                interval(row["differences"][a][b]["mse"]) for row in version["summary"].values())+" |")
        for key,cell in version["summary"].items():
            base = key.replace("dynamic","static") if key.startswith("dynamic") else "native"
            title = "changing minus stationary" if key.startswith("dynamic") else "stationary minus native"
            cols = "" if key == "native" else f" Mean MSE, {title} | Hit change, pp |"
            lines += ["","### "+SCENES[key],"", "| Policy | +6 | +12 | Mean | Hit % |"+cols,
                      "|---|---:|---:|---:|---:|" + ("" if not cols else "---:|---:|")]
            for name,metric in cell["means"].items():
                vals = [f"{metric[k]['mean']:.5f}" for k in ("h6","h12","mse")]
                vals.append(f"{100*metric['hit']['mean']:.1f}" if "hit" in metric else "—")
                if cols:
                    change = cell["changes"][base][name]
                    vals.extend([interval(change["mse"]),interval(change["hit"],100) if "hit" in change else "—"])
                lines.append(f"| {LABELS[name]} | "+" | ".join(vals)+" |")
        lines += ["",f"All {version['replayed']:,} native learned-policy pairs matched the archives. "
                  f"The largest absolute terminal mean discrepancy was {version['max_native_error']:.3g}.",""]
    lines += ["Each cell uses 32 development families, three siblings and three trained pairs. Intervals use "
              "20,000 paired whole-family draws at seed 65433, conditional on these fits with no multiplicity correction. "
              "The JSON contains all terminal horizons, pairs, hits, seed means and family contrasts against each sparse arm. "
              "Recent only has no historical slots. Both known-marker controls are privileged. No model was refit. "
              "The test concerns prediction under a delay shift and does not establish physical success or confirmation-set generalization.",""]
    return "\n".join(lines)


@torch.no_grad()
def run(stage):
    torch.set_num_threads(1)
    arms = STAGES[stage]
    checked = frozen_grid(stage)
    provenance = {}
    hold, enc, changes = [S.load(G.OUT/f"{name}.json",provenance)
                          for name in ("hold_replay","hold_encode","changes_replay")]
    for replay in (hold,changes):
        require(not replay["errors"] and all(G.sha(G.ROOT/p) == sha for p,sha in replay["hashes"].items()),
                "Unverified physical replay")
    require(enc["script"] == G.sha(G.ROOT/"scripts/encode/acquisition_sparse_hold.py")
            and enc["revision"] == "f157467ea509bc356ff9f61fd3c0d840eec5e04e", "Encoder identity changed")
    files = [Path(m.__file__) for m in (H,D,C,S,G,A,P,T)] + [Path(__file__),PLAN,LEARNED/"protocol.md"]
    report = dict(arms=arms, seeds=list(G.SEEDS), stage=stage, data={}, sources=provenance,
                  code={str(path.resolve().relative_to(G.ROOT)):G.sha(path) for path in files},
                  torch=str(torch.__version__), numpy=np.__version__, bootstrap=65433, draws=20000)
    for v in G.NAMES:
        packet = checked[v,"cold4",17][0]
        streams, marks, val, basis = inputs(v, packet, hold, enc, changes, provenance)
        raw = []
        for seed in G.SEEDS:
            models = policies(v,seed,arms,checked,provenance)
            world = C.world(v,seed,checked[v,"cold4",seed][0])
            raw.append(evaluate(streams,world,basis,val,models,marks))
            print("Verified",v,seed,len(raw[-1]["native"]),"policies",flush=True)
        errors = [r["max_mean_error"] for entry in raw for r in entry["native"].values() if "selector" in r]
        report["data"][v] = dict(raw=raw, families=packet["families"], summary=summarize(raw,arms),
                                  replayed=len(errors)*96, max_native_error=max(errors))
    stem = "baselines" if stage == "all" else "baselines_"+stage
    rendered = render(report)
    G.save(G.OUT/(stem+".json"),json.dumps(report,allow_nan=False))
    G.save(G.OUT/(stem+".md"),rendered)
    print(rendered)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=STAGES, default="all")
    run(parser.parse_args().stage)
