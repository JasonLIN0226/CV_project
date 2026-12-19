"""Verify bounded causal replay and time deployment separately from fitting."""
from __future__ import annotations

import json
import os
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import torch

import physical_relative_e3 as e3
from physical_relative_e3 import ROOT, SEEDS, N, rel, st, q


def overwrite(row, mask):
    p, a = row["observed"], row["commands"]
    record = None
    for i in range(1, len(p)-4):
        current = np.array([*p[i-1], *p[i], *a[i-1]], dtype=np.float32)
        if record is None:
            record = current
            continue
        move, turn, waypoint, _ = e3.changes(np.stack([record, current]))
        magnitude = np.linalg.norm(move, axis=1)+50*np.abs(turn)
        code = (4*int(magnitude[1] > magnitude[0])+2*int(turn[0]*turn[1] < 0.)
                +int(np.sum((waypoint[1]-waypoint[0])**2) < 32.**2))
        if mask & (1 << code):
            record = current
    assert record.nbytes == 32
    return record


def causal(rows, pool, labels, seed, mask, workers):
    x, owner, counts, mapping = pool
    n = int(np.searchsorted(owner, N))
    start = time.perf_counter()
    dev = np.vstack([e3.record_features(overwrite(row, mask)[None], row) for row in rows[N:]])
    encoded = time.perf_counter()
    np.testing.assert_array_equal(dev, x[mapping[N:, mask]])
    times = []
    saved_fit = e3.ExtraTreesRegressor.fit
    def timed_fit(self, *args, **kwargs):
        value = saved_fit(self, *args, **kwargs)
        times.append(time.perf_counter())
        return value
    with patch.object(e3.ExtraTreesRegressor, "fit", timed_fit):
        w = e3.pooled_weights(x[:n], counts[:n], owner[:n], labels, dev, seed, workers)
    read = time.perf_counter()
    actions = rel.weighted_planner(w, labels)[0]
    end = time.perf_counter()
    return actions, dict(write_and_features_s=encoded-start, read_and_consistency_s=read-times[0],
                         plan_s=end-read)


def gru(rows, raw, labels, seed, workers):
    model = torch.nn.GRU(5, 8, batch_first=True)
    model.load_state_dict(torch.load(raw/f"gru_{seed}.pt", map_location="cpu", weights_only=True))
    model.eval()
    def encode(batch):
        seq, context = [], []
        for row in batch:
            p, a = row["observed"], row["commands"]
            xx = []
            for i in range(1, len(p)-4):
                R = q.basis(p[i-1, 2])
                xx.append([*(R @ (p[i, :2]-p[i-1, :2])/5), q.sim.wrap(p[i, 2]-p[i-1, 2])*10,
                           *(R @ (a[i-1]-p[i-1, :2])/100)])
            seq.append(torch.tensor(xx, dtype=torch.float32))
            context.append(st.fit.temporal_features(p[-4:], a[-4:])[0])
        lengths = torch.tensor([len(x) for x in seq])
        padded = torch.nn.utils.rnn.pad_sequence(seq, batch_first=True)
        with torch.no_grad():
            state = torch.zeros((1, len(batch), 8))
            for t in range(padded.shape[1]):
                _, next_state = model(padded[:, t:t+1], state)
                state = torch.where((lengths > t)[None, :, None], next_state, state)
        assert state[0, 0].numel()*state.element_size() == 32
        return np.column_stack([state[0].numpy(), np.stack(context)])
    train = encode(rows[:N])
    forest, _ = rel.fit(train, labels, seed, workers)
    start = time.perf_counter()
    dev = encode(rows[N:])
    encoded = time.perf_counter()
    w = rel.weights(forest, train, dev)
    read = time.perf_counter()
    actions = rel.weighted_planner(w, labels)[0]
    end = time.perf_counter()
    return actions, dict(write_and_features_s=encoded-start, read_and_consistency_s=read-encoded, plan_s=end-read)


def main():
    args = q.arguments()
    torch.set_num_threads(1)
    dest, raw = args.base / "runs" / ROOT, args.work.parent / ROOT
    receipt = json.loads((dest/"open.json").read_text())
    assert receipt["choices_sha256"] == q.sha(raw/"e3_choices.npz")
    assert receipt["code_sha256"] == q.sha(Path(e3.__file__))
    with np.load(raw/"e3_choices.npz") as f:
        ids = {k:f[k] for k in ("gru", "causal")}
    rows = st.data_and_tables(args)[0]
    labels = np.stack([r["branches"][int(r["factual"])] for r in rows[:N]])
    rows = [{k:r[k] for k in ("observed", "commands")} for r in rows]
    pool = e3.cache(rows)
    report = dict(job_id=os.environ["SLURM_JOB_ID"], code_sha256=q.sha(Path(__file__)),
                  e3_sha256=q.sha(dest/"open.json"), dev_stations=len(rows)-N, timing={})
    for i, seed in enumerate(SEEDS):
        mask = receipt["selected_masks"][str(seed)]["causal"]
        selected, timed = causal(rows, pool, labels, seed, mask, args.workers)
        np.testing.assert_array_equal(selected, ids["causal"][i])
        recurrent, timed_gru = gru(rows, raw, labels, seed, args.workers)
        np.testing.assert_array_equal(recurrent, ids["gru"][i])
        report["timing"][seed] = dict(causal=timed, gru=timed_gru)
        print("Verified", seed, timed, timed_gru)
    report.update(action_mismatches=0, decisions_per_arm=int(ids["causal"].size))
    q.dump(dest/"audit.json", report)


if __name__ == "__main__":
    main()
