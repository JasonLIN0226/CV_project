import copy

import numpy as np
import pytest
import torch

from bounded_memory.environments.pusht import compression_baselines as baselines
from bounded_memory.environments.pusht import retention_pusht_cog as retention
from bounded_memory.environments.pusht import train_pusht_cog_predictor as predictor
from bounded_memory.methods.framemorrow import pusht as framemorrow
from bounded_memory.methods.pacc.compressor import Compressor


@pytest.fixture
def data():
    rng = np.random.default_rng(7)
    rank, dim = predictor.RANK, predictor.RANK + 2
    basis = np.eye(dim, rank, dtype=np.float32)
    bases = dict(mean=np.zeros(dim, np.float32), std=np.ones(dim, np.float32), proj=basis,
                 proj_mean=np.zeros(dim, np.float32), out_basis=basis,
                 target_mean=np.zeros((len(predictor.HORIZONS), dim), np.float32))
    eps = []
    for i, q in enumerate((9, 12, 10, 8, 13)):
        n = q + baselines.HORIZON + 1
        eps.append(dict(id=str(i), query_frame=q, family_id=str(i), split="train" if i < 3 else "validation",
                        z=rng.standard_normal((n, dim), dtype=np.float32),
                        actions=rng.standard_normal((n - 1, 2), dtype=np.float32),
                        fm_visual=rng.standard_normal((n, 16), dtype=np.float32)))
    return eps, predictor.Predictor(hidden=16).eval(), predictor.Batcher(eps, bases), bases


def test_compressor_reader_matches_native_memory_at_query_and_earlier_clocks(data):
    eps, model, batcher, _ = data
    clocks = [eps[0]["query_frame"], 8]
    pair = [1, 3]
    inputs = baselines._ProjectedEpisodes(eps[:2], batcher, "cpu").inputs([0, 1], clocks)
    present, slots, mask, future, _, _ = batcher.tensors([(dict(e, query_frame=q), pair) for e, q in zip(eps, clocks)])
    with torch.no_grad():
        result = inputs.read(model, inputs.projected[:, pair], inputs.history_actions[:, pair],
                             inputs.ages[:, pair], inputs.valid[:, pair])
        torch.testing.assert_close(result, model(present, slots, mask, future))
    for i, clock in enumerate(clocks):
        assert inputs.valid[i].sum() == clock - predictor.R + 1
        np.testing.assert_array_equal(inputs.fold_actions[i, inputs.valid[i]], eps[i]["actions"][predictor.R - 1:clock])


def test_imitation_energy_compares_to_every_eligible_frame(data):
    eps, model, batcher, bases = data
    e = eps[0]
    q = e["query_frame"]
    history = range(q - predictor.R + 1)
    present, slots, _, future, current, _ = batcher.tensors([(e, [t]) for t in history])
    with torch.inference_mode():
        full = model(present[:1], slots[:, 0][None], torch.ones(1, len(history)), future[:1])
        reference = predictor.decode(full, current[:1], bases)[0].numpy()
    target = retention.full_history_forecasts(model, batcher, bases, eps)[e["id"]]
    np.testing.assert_allclose(target, reference, atol=1e-6)
    pool = [0, 1, q - predictor.R]
    items = [(e, [t for t in pool if t != drop]) for drop in pool]
    pred, observed = predictor.predict(model, batcher, items, bases)
    for picked, expected in [(None, observed), (target, reference)]:
        actual = retention.teacher_energy(model, batcher, bases, e, [(q, pool)], picked)
        np.testing.assert_allclose(actual[0], np.square(pred - expected).mean(axis=(1, 2)), rtol=1e-5, atol=1e-8)


@pytest.mark.parametrize("variant", ["full", "recurrent"])
def test_padding_leaves_each_episodes_compressed_readout_unchanged(data, variant):
    eps, model, batcher, _ = data
    store = baselines._ProjectedEpisodes(eps, batcher, "cpu")
    compressor = Compressor(predictor.RANK, width=16, layers=1).eval()
    with torch.no_grad():
        mixed = store.inputs(np.arange(len(eps)), store.queries)
        batched = mixed.compress(model, compressor, variant)
        for i, clock in enumerate(store.queries):
            single = store.inputs([i], [clock])
            torch.testing.assert_close(batched[i], single.compress(model, compressor, variant)[0])
            torch.testing.assert_close(mixed.full_teacher(model)[i], single.full_teacher(model)[0])


def test_teacher_diagnostics_and_online_selector_use_the_frozen_reader(data, monkeypatch):
    eps, model, batcher, bases = data
    train, val = eps[:3], eps[3:]
    weights = copy.deepcopy(model.state_dict())
    original_train = framemorrow.train

    def train_tiny(*args, **kwargs):
        return original_train(*args, epochs=1, hidden=16, heads=2, layers=1, **kwargs)

    monkeypatch.setattr(framemorrow, "train", train_tiny)
    for method in ("fm_ijepa_teacher_top2", "fm_dinov2_online", "pacc_teacher_full"):
        predictions, kept = baselines.run_compression_baseline(method, train, val, model, batcher, bases, 17)
        assert predictions.shape == (len(val), len(predictor.HORIZONS), len(bases["mean"]))
        assert np.isfinite(predictions).all()
        if method.startswith("fm_"):
            assert all(len(k) == predictor.B and max(k) <= e["query_frame"] - predictor.R for e, k in zip(val, kept))
            reference, _ = predictor.predict(model, batcher, list(zip(val, kept)), bases)
            np.testing.assert_array_equal(predictions, reference)
        else:
            assert kept is None
    for key, value in model.state_dict().items():
        assert torch.equal(value, weights[key])


@pytest.mark.parametrize("variant", ["full", "recurrent"])
def test_interrupted_compressor_continues_exactly(data, variant, monkeypatch, tmp_path):
    eps, model, batcher, bases = data
    store = baselines._ProjectedEpisodes(eps[:3], batcher, "cpu")
    args = model.requires_grad_(False), store, variant, 17, "cpu", len(bases["mean"])
    kwargs = dict(steps=3, batch=3, width=16, layers=1, tag="fixture")
    reference, _ = baselines._train_compressor(*args, **kwargs)

    full_teacher = baselines._Inputs.full_teacher
    path = tmp_path / "training.pt"

    def stop_after_first_step(inputs, reader):
        if path.exists():
            raise InterruptedError()
        return full_teacher(inputs, reader)

    monkeypatch.setattr(baselines._Inputs, "full_teacher", stop_after_first_step)
    with pytest.raises(InterruptedError):
        baselines._train_compressor(*args, **kwargs, checkpoint=path)
    monkeypatch.setattr(baselines._Inputs, "full_teacher", full_teacher)
    resumed, _ = baselines._train_compressor(*args, **kwargs, checkpoint=path)
    for key, value in reference.state_dict().items():
        assert torch.equal(value, resumed.state_dict()[key])


def test_framemorrow_resumes_the_training_family_selection(data, monkeypatch, tmp_path):
    eps, _, batcher, _ = data
    train = baselines._fm_episodes(eps[:3])
    args = train, batcher.std, 17, "cpu"
    kwargs = dict(variant="online", epochs=2, hidden=16, heads=2, layers=1, horizon=baselines.HORIZON)
    reference, expected = framemorrow.train(*args, **kwargs)
    path = tmp_path / "selector.pt"
    loss = framemorrow._loss

    def stop_after_first_epoch(*args):
        if path.exists():
            raise InterruptedError()
        return loss(*args)

    monkeypatch.setattr(framemorrow, "_loss", stop_after_first_epoch)
    with pytest.raises(InterruptedError):
        framemorrow.train(*args, **kwargs, checkpoint=path)
    monkeypatch.setattr(framemorrow, "_loss", loss)
    resumed, actual = framemorrow.train(*args, **kwargs, checkpoint=path)
    assert actual == expected
    for key, value in reference.state_dict().items():
        assert torch.equal(value, resumed.state_dict()[key])
