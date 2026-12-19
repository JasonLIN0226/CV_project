"""CPU structural checks on development tensors using untrained models."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from scripts.train_scorer import acquisition_pusht as A
from scripts.evaluate import acquisition_pusht as E


def check(work, version):
    root = work / version
    b = A.load(root / "bases.pt", "cpu")
    dev = A.load(root / "validation.pt", "cpu")
    fit = A.read_train(root / "train.pt", "cpu")
    groups = A.json.loads((root / "groups.json").read_text())
    torch.manual_seed(311)
    tr = {k: x[:128] for k, x in fit.items()}
    recent = A.Reader()
    empty, shared, full = [A.Reader(True) for _ in range(3)]
    actor = A.F.R.Scorer()
    with patch.object(A, "EPOCHS", 1):
        A.fit_reader(tr, b, recent, 83, "recent")
        for model, mode in zip((empty, shared, full), ("empty", "diverse", "full")):
            A.fit_reader(tr, b, model, 83, mode, recent)
    actor.eval()
    for control in (True, False):
        d = E.view(dev, control)
        donor = A.donors(groups, d["q"])
        assert all(groups[i] != groups[j] and d["q"][i] <= d["q"][j] for i, j in enumerate(donor))
        sub = torch.where(d["q"] == d["q"].mode().values)[0][:12]
        few = {key: value[sub] for key, value in d.items()}
        paired = [groups[x] for x in sub]
        sample = A.evaluate(few, b, recent, empty, shared, full, actor, paired)
        assert set(sample["mse"]) == set(sample["raw_mse"])
        assert sample["table_error"] < 5e-5
        values = E.score(few, b, recent, shared, actor, torch.tensor(sample["kept"]["A4"]),
                         torch.tensor(sample["kept"]["A3"]), torch.tensor(sample["kept"]["A3"]),
                         torch.arange(len(sub)).roll(1))
        for key, arm in [("own", "A4"), ("random", "A2"), ("fifo", "A3"), ("stochastic", "A4_stochastic")]:
            np.testing.assert_allclose(values[key], np.mean(sample["mse"][arm], axis=1), atol=5e-5, rtol=0)
    print("All validation shapes and matching checks passed", version)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    args = parser.parse_args()
    for version in ("v5b", "v5c"):
        check(args.work, version)
