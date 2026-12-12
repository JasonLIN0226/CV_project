"""Check forecast origins, loss weights, stochastic recursion and greedy trajectory bookkeeping."""
import sys
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from bounded_memory.methods.deletion_cost import motion_v2 as dc, motion_v2_exact as ex
from motion_v2_fakes import FakeAssets, raw_episode

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.prepare_data.motion_v2_per_step import earlier_tables
from scripts.train_scorer.motion_v2_per_step import forecast_paths, weighted_costs
from scripts.train_scorer import motion_v2_per_step as study


@pytest.fixture(scope="module")
def small():
    assets = FakeAssets()
    eps, tables, stages = [], {}, []
    for e, q in enumerate((8, 6, 9)):
        ep = raw_episode(e, assets, np.random.default_rng(e))
        ep["rec"]["query"] = q
        eps.append(ep)
        tables[ep["rec"]["id"]] = dc.pair_table(assets, ep)
        stages.append(earlier_tables(assets, ep))
    return assets, eps, tables, ex.pack(assets, eps, tables, "cpu"), stages


def test_clock_tables_use_post_deletion_memory_and_correct_future(small):
    assets, eps, _, _, _ = small
    ep = eps[0]
    clocks = np.arange(6, ep["rec"]["query"] + 1)
    path = np.stack([np.zeros_like(clocks), clocks - 4], axis=-1)
    loss = forecast_paths(assets, ep, path[None])[0]
    for t, kept, row in zip(clocks, path, loss):
        queried = dict(ep, rec=dict(ep["rec"], query=int(t)))
        direct = assets.losses([(queried, kept)])["position"].mean(0)[0]
        np.testing.assert_allclose(dc.pair_table(assets, ep, clock=t)[:, kept[0], kept[1]], direct,
                                   rtol=1e-5, atol=1e-7)
        np.testing.assert_allclose(row, direct, rtol=1e-5, atol=1e-7)
    illegal = path.copy()
    illegal[0, 1] += 1
    with pytest.raises(ValueError):
        forecast_paths(assets, ep, illegal[None])


@pytest.mark.parametrize("weight", [0., .5, 1.])
def test_expected_value_and_gradient_match_enumerated_forecasts(small, weight):
    assets, eps, tables, pk, vectors = small
    mixed, stages = weighted_costs(pk, vectors, weight)
    scorer = ex.StatScorer(width=8)
    norm_np = ex.identity_norm()
    norm = ex.tensor_norm(norm_np, "cpu")
    order = ex.by_query(pk, torch.arange(len(eps)))
    got = ex.risk(scorer, norm, mixed, order, stage_costs=stages)
    expected = []
    for e in order.tolist():
        ep, q = eps[e], eps[e]["rec"]["query"]
        earlier = {t: dc.pair_table(assets, ep, clock=t) for t in range(6, q)}
        # Each prefix ends at its forecast origin; branch probabilities reach the surviving pair there.
        def value(t, kept):
            a = t - 4
            pool = (*kept, a)
            prior = dc.salience(assets, ep, t, pool)
            z = ex.pool_statistics_reference(prior, pool)
            logits = (-scorer.alpha * torch.tensor(np.log(np.maximum(prior, ex.PRIOR_FLOOR))).float()
                      + scorer.stats(torch.tensor(z).float()))
            outcomes = []
            for drop in range(3):
                i, j = [c for d, c in enumerate(pool) if d != drop]
                if t == q:
                    outcomes.append(torch.as_tensor(tables[ep["rec"]["id"]][:, i, j].mean()).float()
                                    * (weight if q > 6 else 1.))
                else:
                    charge = earlier[t][:, i, j].mean() * (1 - weight) / (q - 6)
                    outcomes.append(value(t + 1, (i, j)) + charge)
            return (torch.softmax(logits, -1) * torch.stack(outcomes)).sum()
        expected.append(value(6, (0, 1)))
    expected = torch.stack(expected)
    torch.testing.assert_close(got, expected, atol=2e-6, rtol=1e-5)
    params = list(scorer.parameters())
    for g, ref in zip(torch.autograd.grad(got.sum(), params), torch.autograd.grad(expected.sum(), params)):
        torch.testing.assert_close(g, ref, atol=3e-6, rtol=2e-4)
    if weight == 1:
        torch.testing.assert_close(got, ex.risk(scorer, norm, pk, order), atol=0, rtol=0)


def test_greedy_path_and_unequal_episode_lengths(small):
    assets, eps, _, pk, vectors = small
    mixed, stages = weighted_costs(pk, vectors)
    model, norm = ex.StatScorer(8), ex.tensor_norm(ex.identity_norm(), "cpu")
    order = ex.by_query(pk, torch.arange(len(eps)))
    path = ex.greedy(model, norm, pk, chunk=1, return_history=True)
    np.testing.assert_array_equal(path[np.arange(len(eps)), pk.q.numpy()], ex.greedy(model, norm, pk))
    want = []
    for e in order.tolist():
        q = int(pk.q[e])
        assert (path[e, :6] == -1).all() and (path[e, q + 1:] == -1).all()
        traj = path[e, 6:q + 1]
        prev = (0, 1)
        for t, kept in enumerate(traj, 6):
            assert set(kept) <= {*prev, t - 4}
            prev = kept
        losses = forecast_paths(assets, eps[e], traj[None])[0]
        want.append((losses[-1].mean() + losses[:-1].mean()) / 2 if q > 6 else losses[-1].mean())
    np.testing.assert_allclose(ex.risk(model, norm, mixed, order, hard=True, stage_costs=stages).detach(),
                               want, atol=2e-6, rtol=1e-5)


def test_complete_evaluation_agrees_for_identical_policies(tmp_path, monkeypatch):
    assets = FakeAssets()
    eps, tables = [], {}
    for i in range(4):
        ep = raw_episode(i, assets, np.random.default_rng(i))
        ep["rec"]["query"] = 10 + i // 2
        ep["meta"].update(t_c=2, end=4, visible=np.ones_like(ep["meta"]["sufficient"]))
        eps.append(ep)
        tables[ep["rec"]["id"]] = dc.pair_table(assets, ep)
    pk = ex.pack(assets, eps, tables, "cpu")
    monkeypatch.setattr(study, "ROOT", tmp_path)
    monkeypatch.setattr(study, "split", lambda *args, **kwargs: (eps, tables, pk))
    seeds = (17, 29, 43)
    archives = tmp_path / "runs/matched_targets_20261210/motion"
    archives.mkdir(parents=True)
    run = tmp_path / "checkpoints"
    run.mkdir()
    norm = ex.identity_norm()
    model = ex.StatScorer(8)
    state = model.state_dict()
    monkeypatch.setattr(study, "load_saved", lambda *args: (norm, state, None, None))
    kept = ex.greedy(model, ex.tensor_norm(norm, "cpu"), pk)
    terminal = study.final_pair_losses(tables, eps, kept)
    for seed in seeds:
        torch.save(dict(seed=seed, final_weight=.5, norm=norm, last=state), run / f"per_step_seed{seed}.pt")
        np.savez(archives / f"motion_seed{seed}.npz", ids=pk.ids, real_kept=kept, real_loss=terminal)
    study.evaluate(assets, {"exact_risk": {"width": 8, "check2": [0, 2]}}, run, tmp_path)
    result = json.loads((tmp_path / "summary.json").read_text())
    assert result["matched_final_pair_fraction"] == 1
    assert result["decision_forecasts_per_policy"] == sum(ep["rec"]["query"] - 5 for ep in eps)
    for endpoint in result["endpoints"].values():
        assert endpoint["per_step_minus_final_only"]["ci95"] == [0, 0]
    with np.load(tmp_path / "check2.npz") as rows:
        np.testing.assert_array_equal(rows["position_mse"][0, 0, np.arange(4), rows["q"]], terminal)
