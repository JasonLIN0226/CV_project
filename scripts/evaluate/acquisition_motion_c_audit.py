"""Report C stochastic deployment separately and audit within-model paired comparisons."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.evaluate import acquisition_motion as ev
from scripts.evaluate import acquisition_motion_c as ce
from scripts.evaluate import acquisition_motion_extensions as extra
from scripts.train_scorer import acquisition_motion as acq


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    for opt in ("root", "run", "out", "step2"):
        p.add_argument("--"+opt, type=Path, required=True)
    args = p.parse_args()
    start = acq.now()
    batch, prep, _ = ev.eval_data(args, "cpu")
    labels = ce.score_targets(batch, prep)
    arms = ["A4", "C0_3", "C1_3", "C2_3", "C2_reader_3"]
    result, per_seed = {}, {}
    adapter_calls = 0
    for seed in acq.SEEDS:
        base, _, original, actors = ev.load_fixed(args.run, seed, "cpu")
        q = batch["q"]
        rows = torch.arange(len(q))
        recent = ce.evaluate(base(acq.context(batch, rows, q)), labels, rows, q).numpy()
        for s, writer in actors.items():
            cell = f"c_r{seed}_s{s}"
            per_seed[cell] = {}
            ref = acq.online(writer, batch)
            with np.load(args.out / f"{cell}_outcomes.npz", allow_pickle=False) as logged:
                for arm in arms:
                    if arm == "A4":
                        adapter, actor = original, writer
                    else:
                        ckpt = extra.weights(args.run / cell / f"{arm}.pt")
                        adapter = ev.load_model(acq.Residual, ckpt["adapter"], "cpu")
                        actor = ev.load_model(acq.Selector, ckpt["actor"], "cpu")
                    test, cue_pair, calls = extra.evaluate(batch, labels, base, adapter, actor, ref)
                    adapter_calls += calls
                    for k in ("native", "fixed", "informative", "random", "fifo"):
                        np.testing.assert_allclose(logged[f"{arm}_{k}"], test[k], atol=1e-6, rtol=1e-5)
                    contrasts = {"stochastic": test["stochastic"], "native_minus_A0": test["native"]-recent,
                                 "stochastic_minus_native": test["stochastic"]-test["native"],
                                 "native_minus_foreign": test["native"]-test["swap"]}
                    for k1, k2 in [("informative", "mask"), ("informative", "other_sibling"),
                                   ("native", "mask"), ("fixed", "mask"), ("native", "fixed"),
                                   ("informative", "native"), ("native_early", "mask_early"),
                                   ("native_short", "mask_short"), ("older_visible_short_visible", "mask_short_visible")]:
                        contrasts[k1+"_minus_"+k2] = logged[f"{arm}_{k1}"]-logged[f"{arm}_{k2}"]
                    result.setdefault(arm, []).append(contrasts)
                    per_seed[cell][arm] = dict(stochastic=contrasts["stochastic"].mean(0).tolist(),
                                                cue_keep=float(cue_pair.mean()))
            print("checked", cell)
    rng = np.random.default_rng(49210)
    paired = {arm: {k: ce.interval(np.mean([x[k] for x in values], 0), rng)
                    for k in values[0]} for arm, values in result.items()}
    n = len(acq.SEEDS)**2
    report = {"columns": ["raw", "position"], "paired": paired, "per_seed": per_seed,
              "adapter_calls": adapter_calls, "base_calls": (len(acq.SEEDS)+n*len(arms))*len(rows),
              "seconds": acq.now()-start}
    (args.out / "c_audit.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
