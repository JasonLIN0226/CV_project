from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from bounded_memory.environments.pusht import other_baselines as policies
from bounded_memory.environments.pusht import train_pusht_cog_predictor as P


def _bases():
    return {"mean": np.zeros(P.RANK, np.float32), "std": np.ones(P.RANK, np.float32),
            "proj_mean": np.zeros(P.RANK, np.float32), "proj": np.eye(P.RANK, dtype=np.float32),
            "target_mean": np.zeros((len(P.HORIZONS), P.RANK), np.float32),
            "out_basis": np.eye(P.RANK, dtype=np.float32)}


def _episode(i, split, q):
    rng = np.random.default_rng(i)
    n = q + max(P.HORIZONS) + 1
    return {"id": str(i), "family_id": str(i // 3), "split": split, "query_frame": q,
            "actions": rng.normal(size=(n - 1, 2)).astype(np.float32),
            "z": rng.normal(size=(n, P.RANK)).astype(np.float32)}


def test_surprise_uses_only_matured_held_action_forecasts():
    class Persistence(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(0.0))

        def forward(self, present, slots, mask, future):
            assert not mask.any() and not slots.any()
            expected_action = present.reshape(len(mask), P.R, P.RANK + 2)[:, -1, -2:]
            assert torch.equal(future, expected_action[:, None].expand_as(future))
            return self.weight.expand(len(mask), len(P.HORIZONS), P.RANK)

    e = _episode(0, "validation", q=24)
    e["z"][:] = 0
    e["z"][10] = 1
    available = e["z"][:e["query_frame"] + 1]
    batcher = SimpleNamespace(p={e["id"]: available}, std={e["id"]: available})
    assert policies._select_surprise([e], Persistence(), batcher, _bases()) == [[10, 16]]


def test_pafu_and_controls_use_the_released_predictor(monkeypatch):
    train = [_episode(i, "train", 14 + i % 2) for i in range(3)]
    val = [_episode(i, "validation", 17) for i in range(3, 6)]
    bases = _bases()
    batcher = P.Batcher(train + val, bases)
    predictor = P.Predictor(hidden=12).eval()
    before = {k: v.clone() for k, v in predictor.state_dict().items()}
    monkeypatch.setattr(policies, "_train_attention_teacher", partial(policies._train_attention_teacher, epochs=1))
    monkeypatch.setattr(policies.pafu, "train", partial(policies.pafu.train, steps=3))
    results = policies.run_other_baselines(policies.OTHER_METHODS, train, val, predictor, batcher, bases, 17)
    for name, (predictions, kept) in results.items():
        assert np.isfinite(predictions).all()
        for e, pair in zip(val, kept):
            assert len(pair) == len(set(pair)) == P.B
            assert min(pair) >= 0 and max(pair) <= e["query_frame"] - P.R
        reference, _ = P.predict(predictor, batcher, list(zip(val, kept)), bases)
        np.testing.assert_array_equal(predictions, reference, err_msg=name)
    assert results["keep_first"][1] == [[0, 1]] * len(val)
    assert results["weaver_sparse"][1] == [[5, 10]] * len(val)
    assert all(torch.equal(before[k], v) for k, v in predictor.state_dict().items())
    assert all(len(view.p) == view.q + 1 for view in policies._views(val, batcher))
    with pytest.raises(ValueError, match="training episodes only"):
        policies._teacher_data(train + val, batcher, bases, "cpu")
