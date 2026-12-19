"""CPU development scoring after all six independent Apple GPU selectors are frozen."""
import fcntl
from pathlib import Path
import sys
from time import monotonic
from types import SimpleNamespace

import numpy as np
import torch

from scripts.aggregate_results import acquisition_delay as R
from scripts.train_scorer import acquisition_delay_local as T

P, E, X = T.P, R.E, T.X
WORK, OUT = T.WORK, T.OUT


def verify():
    fit = P.read(OUT/"fit.json")
    meta = T.tables()
    T.checked()
    sign = dict(**meta["signature"], origin=meta["origin"], parity=P.digest(OUT/"parity.json"), gpu=str(T.DEVICE))
    if (fit["signature"] != sign or set(fit["metrics"]) != set(T.KEYS) or T.KEYS != R.KEYS
            or fit["tables"] != meta["banks"] or fit["states_per_epoch"] != meta["states_per_epoch"]):
        raise ValueError("Incomplete or inconsistent local fit")
    for key in T.KEYS:
        if fit["metrics"][key] != T.verify_arm(WORK/key, sign):
            raise ValueError(f"Changed training receipt {key}")
    return fit


def evaluate(model, panels, verify):
    entries = [E.score(model, *data, verify=verify) for data in panels.values()]
    values = torch.stack([torch.cat((y, idx.float()), 1) for y, idx in entries]).numpy()
    if values.shape != (2,96,len(E.METRICS)+2) or not np.isfinite(values).all():
        raise ValueError("Invalid epoch scores")
    for index in (0,4):
        np.testing.assert_allclose(values[...,index+2], values[...,index:index+2].mean(-1), atol=1e-6)
    if not ((values[...,7] < values[...,8]) & (values[...,7] >= 0) & (values[...,8] <= 52)
            & np.isin(values[...,3], (0,1))).all():
        raise ValueError("Invalid kept pair or hit rate")
    return values


def report(scores):
    lines = ["# PushT B6 · Single Apple GPU replication", "",
             "World-model seed 43 and selector seed 127, with distractors. The [protocol](protocol.md) "
             "uses 32 development families. Each row compares increasing delay with both controls. "
             "Negative differences favor increasing delay. Intervals condition on this one fit per arm.", ""]
    primary = scores["native"]["mixed"]["mixed"]
    lines.append("Both primary intervals lie below zero." if primary["passes"]
                 else "The primary comparison did not establish an advantage over both controls.")
    lines += ["", "This single seed pair cannot complete the [H200 grid](../acquisition_delay_20261213/protocol.md). "
              "The outcome measures forecasts. It leaves physical task success open.", ""]
    for panel, name in zip(E.PANELS, ("Original display", "Earlier display")):
        lines += ["## "+name, "",
                  "| Training | Metric | Native | Increasing | Shuffled | Δ vs native [95%] | Δ vs shuffled [95%] |",
                  "|---|---|---:|---:|---:|---:|---:|"]
        for objective in X.OBJECTIVES:
            for metric in E.METRICS:
                entry = scores[panel][objective][metric]
                means, contrasts = entry["means"], entry["contrasts"]
                lines.append(f"| {objective} | {metric} | {means['native']:.6f} | {means['increasing']:.6f} | "
                             f"{means['shuffled']:.6f} | {R.uncertainty(contrasts['native'])} | "
                             f"{R.uncertainty(contrasts['shuffled'])} |")
        lines.append("")
    lines += ["[Scores and diagnostic summaries](results.json) · [Training](fit.json) · "
              "[Parity checks](parity.json) · [Cost tables](tables.json)", ""]
    return "\n".join(lines)


def main():
    target = OUT/"results.json"
    if target.exists():
        raise FileExistsError(target)
    start = monotonic()
    fit = verify()
    args = SimpleNamespace(work=T.S.DATA, out=T.L.REF)
    panels, diagnostics, info = E.inputs(args, T.V, T.SEED, fit, T.CPU)
    if tuple(panels) != E.PANELS:
        raise ValueError("Wrong development panel order")
    n = T.D.PANEL
    train, costs = T.A.load(T.CACHE/"0.pt", T.CPU)
    train, costs = ({k:v[:n].clone() for k,v in pool.items()} for pool in (train, costs))
    torch.testing.assert_close(train["q"], diagnostics["train"]["q"][:n])
    marks = diagnostics["train"]["native"][:n]
    model = T.F.R.Scorer().eval()
    groups = diagnostics["validation"]["groups"]
    draws = np.random.default_rng(20261212).integers(0, 32, (20000, 32))
    setup = monotonic()-start
    traces, details = {}, {}
    score_time = credit_time = 0.
    for key in T.KEYS:
        model.load_state_dict(T.A.load(WORK/key/"epoch_30.pt", T.CPU))
        now = monotonic()
        final = evaluate(model, panels, True)
        score_time += monotonic()-now
        print("Epoch 30", key, final[0,:,:7].mean(0))
        traces[key] = np.empty((31,*final.shape), dtype=final.dtype)
        traces[key][-1] = final
    pack = dict(final={key:t[-1].tolist() for key,t in traces.items()}, families=groups)
    results = R.panel([pack], groups, draws)
    print("Primary", results["native"]["mixed"]["mixed"])
    for key in T.KEYS:
        events = details[key] = {}
        for epoch in range(31):
            model.load_state_dict(T.A.load(WORK/key/f"epoch_{epoch:02d}.pt", T.CPU))
            if epoch < 30:
                now = monotonic()
                traces[key][epoch] = evaluate(model, panels, epoch == 0)
                score_time += monotonic()-now
            if epoch in E.EPOCHS:
                now = monotonic()
                events[str(epoch)] = E.credit(model, train, costs, marks, key.startswith("mixed_"))
                credit_time += monotonic()-now
        np.testing.assert_allclose(traces[key][0], traces[T.KEYS[0]][0], atol=1e-6)
        print("Scored all epochs and credit", key, monotonic()-start)
    arrays = WORK/"epochs.npz"
    with arrays.with_suffix(".tmp").open("wb") as stream:
        np.savez_compressed(stream, **traces)
    arrays.with_suffix(".tmp").replace(arrays)
    X.write_json(WORK/"diagnostics.json", details)
    metrics = {key:{e:item["summary"] for e,item in data.items()} for key,data in details.items()}
    metadata = dict(**pack, fit=fit, development=info, panels=list(E.PANELS), contrasts=results,
                    columns=list(E.METRICS)+["first","second"], scores=P.digest(arrays),
                    learning={k:v[:,:,:,:len(E.METRICS)].mean(2).tolist() for k,v in traces.items()},
                    credit=metrics, full_credit=P.digest(WORK/"diagnostics.json"),
                    scripts={str(p.name):P.digest(p) for p in map(Path,(__file__, E.__file__, R.__file__))},
                    setup_seconds=setup, score_seconds=score_time, credit_seconds=credit_time, seconds=monotonic()-start)
    X.write_json(target, metadata)
    (OUT/"results.md").write_text(report(results))
    print("Complete", target)


if __name__ == "__main__":
    sys.addaudithook(T.A.block_private)
    with (WORK/"run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
