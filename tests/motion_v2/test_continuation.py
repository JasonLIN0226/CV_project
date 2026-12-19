"""Compare reservoir credit with explicit suffixes and an independently enumerated actor update."""
import functools
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from bounded_memory.methods.deletion_cost import motion_v2 as dc, motion_v2_exact as ex
from motion_v2_fakes import FakeAssets, raw_episode

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.prepare_data.motion_v2_per_step import earlier_tables
from scripts.train_scorer import motion_v2_per_step as study
from scripts.train_scorer import motion_v2_continuation as comparison


@pytest.fixture(scope="module")
def example():
    assets = FakeAssets()
    eps, tables = [], {}
    for e, q in enumerate((9, 7, 8)):
        ep = raw_episode(e, assets, np.random.default_rng(e))
        ep["rec"]["query"] = q
        eps.append(ep)
        tables[ep["rec"]["id"]] = dc.pair_table(assets, ep)
    pk = ex.pack(assets, eps, tables, "cpu")
    return assets, eps, tables, pk, [earlier_tables(assets, ep) for ep in eps]


@pytest.mark.parametrize("dense", [False, True])
def test_actor_update_uses_own_prefix_and_fixed_suffix(example, dense):
    assets, eps, tables, pk, vectors = example
    fit, stages = study.weighted_costs(pk, vectors) if dense else (pk, None)
    fixed = ex.continuation_values(fit, stages)
    model = ex.StatScorer(8)
    with torch.no_grad():
        model.stats[-1].weight.normal_(std=.35)
    norm = ex.tensor_norm(ex.identity_norm(), "cpu")
    rows = ex.by_query(pk, torch.arange(len(eps)))
    actual = ex.risk(model, norm, fit, rows, stage_costs=stages, credit=fixed)
    regular = ex.risk(model, norm, fit, rows, stage_costs=stages)
    torch.testing.assert_close(actual, regular, atol=0, rtol=0)
    expected = actual.new_zeros(())
    for e, ep in enumerate(eps):
        q = ep["rec"]["query"]
        immediate = {t: dc.pair_table(assets, ep, clock=t).mean(0) for t in range(6, q + 1)}
        def cost(t, kept):
            if t == q:
                return immediate[t][kept] * (.5 if dense else 1.)
            return immediate[t][kept] * (.5 / (q - 6) if dense else 0.)
        @functools.lru_cache(None)
        def after(t, kept):
            value = cost(t, kept)
            if t < q:
                a = t + 1 - 4
                pool = (*kept, a)
                prob = np.array([1, 1, a - 1]) / (a + 1)
                value += sum(p * after(t + 1, tuple(v for j, v in enumerate(pool) if j != d))
                             for d, p in enumerate(prob))
            return value
        def visit(t, i, j, prefix):
            a = t - 4
            pool = (i, j, a)
            cand = [tuple(v for n, v in enumerate(pool) if n != d) for d in range(3)]
            label = [after(t, k) for k in cand]
            stored = [fixed[a][e, x, y].item() for x, y in cand]
            np.testing.assert_allclose(stored, label, rtol=2e-6, atol=2e-7)
            logits, _ = ex.stage_logits(model, norm, pk, torch.tensor([e]), a, torch.tensor([[i]]), torch.tensor([[j]]))
            p = logits[0, 0].softmax(-1)
            local = prefix * torch.dot(p, p.new_tensor(label))
            if t < q:
                for d, (x, y) in enumerate(cand):
                    local = local + visit(t + 1, x, y, prefix * p[d].detach())
            return local
        expected = expected + visit(6, 0, 1, 1.)
    params = list(model.parameters())
    for g, ref in zip(torch.autograd.grad(actual.sum(), params), torch.autograd.grad(expected, params)):
        torch.testing.assert_close(g, ref, atol=3e-6, rtol=2e-4)
    own_q = ex.continuation_values(fit, stages, model=model, norm=norm)
    identity = ex.risk(model, norm, fit, rows, stage_costs=stages, credit=own_q)
    for g, ref in zip(torch.autograd.grad(identity.sum(), params), torch.autograd.grad(regular.sum(), params)):
        torch.testing.assert_close(g, ref, atol=2e-6, rtol=2e-4)
    path = ex.greedy(model, norm, pk, return_history=True)
    different, excess = comparison.disagreements(pk, own_q, own_q, path)
    assert not np.any(different) and not np.any(excess)


def test_four_arm_evaluation_preserves_pairs_and_clocks(example, tmp_path, monkeypatch):
    assets, eps, tables, pk, _ = example
    norm, model = ex.identity_norm(), ex.StatScorer(8)
    state = model.state_dict()
    path = ex.greedy(model, ex.tensor_norm(norm, "cpu"), pk, return_history=True)
    paths = np.tile(path[None, None], (2, 3, 1, 1, 1))
    loss = np.full(paths.shape, np.nan, np.float64)
    for e, ep in enumerate(eps):
        q = ep["rec"]["query"]
        loss[:, :, e, 6:q + 1] = study.forecast_paths(assets, ep, path[e:e + 1, 6:q + 1])[0]
        i, j = path[e, q]
        loss[:, :, e, q] = tables[ep["rec"]["id"]][:, i, j]
    archive = tmp_path / "runs/motion_v2_per_step_20261210"
    archive.mkdir(parents=True)
    np.savez(archive / "check2.npz", q=pk.q.numpy(), kept=paths, ids=pk.ids, seeds=study.SEEDS,
             arms=study.ARMS, position_mse=loss, cue_pair=path[np.arange(len(eps)), pk.q.numpy()],
             scene_pairs=[ep["rec"]["pair"] for ep in eps])
    monkeypatch.setattr(comparison, "ROOT", tmp_path)
    monkeypatch.setattr(study, "split", lambda *args, **kwargs: (eps, tables, pk))
    monkeypatch.setattr(study, "load_saved", lambda *args: (norm, state, None, None))
    for name, weight in zip(study.ARMS, (1., .5)):
        for seed in study.SEEDS:
            torch.save(dict(credit="reservoir", seed=seed, final_weight=weight, norm=norm, last=state),
                       tmp_path / f"reservoir_{name}_seed{seed}.pt")
    comparison.evaluate(assets, {"exact_risk": {"width": 8, "check2": [0, 2]}}, tmp_path, tmp_path)
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["fraction_same_deployed_final_pair_by_objective"] == [1., 1.]
    for endpoint in summary["endpoints"].values():
        for name in study.ARMS:
            assert endpoint[name]["reservoir_minus_own"]["ci95"] == [0., 0.]
        assert endpoint["interaction_mixed_minus_terminal"]["ci95"] == [0., 0.]
