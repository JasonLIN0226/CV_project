"""No-fit measurement of temporal information available in the Motion A inputs."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.evaluate import acquisition_motion as ev
from scripts.train_scorer import acquisition_motion as acq


def contrast_rows(y, ix):
    first, second = ix[:, 0], ix[:, 1]
    rows = torch.arange(len(ix))
    return y[rows, second, 0] - y[rows, first, 0]


def stats(x):
    values = x.numpy().reshape(96, 2).mean(1)
    rng = np.random.default_rng(934)
    draw = rng.integers(len(values), size=(20000, len(values)))
    return {"mean": float(values.mean()), "interval": np.quantile(values[draw].mean(1), [.025, .975]).tolist()}


def family_distinguishability(batch, slots):
    obs = acq.memory(batch, torch.arange(len(slots)), batch["q"], slots)[0]
    exact = (obs[::2] == obs[1::2]).all((1, 2))
    time = (slots[::2] != slots[1::2]).any(1)
    good = acq.gather(batch["good"], torch.arange(len(slots)), slots)
    return torch.stack([(~exact).float(), time.float(), good.any(1).float().reshape(-1, 2).mean(1),
                        good.all(1).float().reshape(-1, 2).mean(1)], 1)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    for opt in ("run", "root", "out", "step2"):
        p.add_argument("--"+opt, type=Path, required=True)
    args = p.parse_args()
    batch, prep, _ = ev.eval_data(args, "cpu")
    oracle = batch["diagnostic"]
    truth = contrast_rows(batch["xy"], oracle)
    assert (truth.abs() > 0).all()
    full = ev.decode(batch["raw"], prep)
    reconstructed = batch["x"] * prep["xs"] @ prep["proj"].T * prep["std"] + prep["mean"]
    projected = ev.decode(reconstructed, prep)
    metric = {}
    rows = torch.arange(len(oracle))
    for name, source in (("raw", full), ("input_pca", projected)):
        displacement = contrast_rows(source, oracle)
        pred = acq.gather(source, rows, oracle)[:, :, 0]
        pos = acq.gather(batch["xy"], rows, oracle)[:, :, 0]
        metric[name] = {"direction": stats((displacement.sign()==truth.sign()).double()),
                        "coordinate_mse": stats((pred-pos).square().mean(1))}
    signals = {}
    for seed in acq.SEEDS:
        _, _, _, actors = ev.load_fixed(args.run, seed, "cpu")
        for name, slots in ev.primary_slots(batch, actors).items():
            value = family_distinguishability(batch, slots)
            signals.setdefault("A4" if name.startswith("A4") else name, []).append(value)
    data = {k: torch.stack(v).mean(0) for k, v in signals.items()}
    columns = ("different_legal_inputs", "different_slot_times", "one_or_more_informative", "two_informative")
    measured = {k: {name: stats(v[:, i].repeat_interleave(2).double()) for i, name in enumerate(columns)}
                for k, v in data.items()}
    report = {"scope": "post hoc. Frozen historical decoder and privileged times. No fitting or checkpoint selection.",
              "direction": metric, "pair_inputs": measured}
    (args.out / "input_diagnostic.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
