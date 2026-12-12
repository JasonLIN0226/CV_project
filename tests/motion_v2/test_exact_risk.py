"""Software checks for methods/deletion_cost/motion_v2_exact.py on synthetic episodes (no measurement)."""
import numpy as np
import pytest
import torch

from bounded_memory.methods.deletion_cost import motion_v2 as dc
from bounded_memory.methods.deletion_cost import motion_v2_exact as ex

from motion_v2_fakes import FakeAssets, raw_episode  # tests/motion_v2 is on sys.path under pytest


@pytest.fixture(scope="module")
def world():
    assets, rng = FakeAssets(), np.random.default_rng(5)
    eps = [raw_episode(i, assets, rng, split="train") for i in range(10)]
    tables = {ep["rec"]["id"]: dc.pair_table(assets, ep) for ep in eps}
    return assets, eps, tables, ex.pack(assets, eps, tables, "cpu")


def random_scorer(seed=0, width=16):
    torch.manual_seed(seed)
    model = dc.ScorerV2(width)
    with torch.no_grad():
        torch.nn.init.normal_(model.head[-1].weight, std=0.5)
        model.alpha.fill_(2.0)
    return model.eval()


def test_batched_logits_match_the_single_state_path(world):
    assets, eps, _, pk = world
    model, norm = random_scorer(), ex.fit_normalization(pk)
    tnorm, rng = ex.tensor_norm(norm, "cpu"), np.random.default_rng(1)
    for e, ep in enumerate(eps):
        q = ep["rec"]["query"]
        for _ in range(6):
            a = int(rng.integers(2, q - 3))
            i, j = sorted(rng.choice(a, 2, replace=False).tolist())
            x, c, prior = dc.observe(assets, ep, a + 4, (i, j, a))
            x, c = dc.normalize(norm, x[None], c[None])
            with torch.inference_mode():
                want = model(torch.as_tensor(x), torch.as_tensor(c), torch.as_tensor(prior[None]))[0]
                rows = torch.tensor([e])
                full, _ = ex.stage_logits(model, tnorm, pk, rows, a)
                one, _ = ex.stage_logits(model, tnorm, pk, rows, a, torch.tensor([[i]]), torch.tensor([[j]]))
            torch.testing.assert_close(full[0, pk.pos[a][i, j]], want, atol=2e-4, rtol=1e-4)
            torch.testing.assert_close(one[0, 0], want, atol=2e-4, rtol=1e-4)


def test_greedy_is_rollout_and_step_zero_is_attention(world):
    assets, eps, tables, pk = world
    identity = dc.identity_norm()
    untrained = dc.ScorerV2(width=16)
    assert ex.greedy(untrained, ex.tensor_norm(identity, "cpu"), pk).tolist() == dc.rollout(assets, eps, untrained, identity, "cpu")
    model, norm = random_scorer(3), ex.fit_normalization(pk)
    kept = ex.greedy(model, ex.tensor_norm(norm, "cpu"), pk)
    assert kept.tolist() == dc.rollout(assets, eps, model, norm, "cpu")
    hard = ex.mean_risk(model, ex.tensor_norm(norm, "cpu"), pk, hard=True)
    looked_up = np.array([tables[ep["rec"]["id"]].mean(0)[a, b] for ep, (a, b) in zip(eps, kept)])
    np.testing.assert_allclose(hard, looked_up, rtol=1e-5)


def test_soft_risk_is_the_exact_expectation(world):
    assets, eps, tables, pk = world
    model, norm = random_scorer(7), ex.fit_normalization(pk)
    soft = ex.mean_risk(model, ex.tensor_norm(norm, "cpu"), pk)
    for e in np.argsort([ep["rec"]["query"] for ep in eps])[:3]:
        want = ex.brute_force(assets, eps[e], tables[eps[e]["rec"]["id"]], model, norm, "cpu")
        assert soft[e] == pytest.approx(want, rel=2e-4)


def test_salient_rule_limits(world):
    _, eps, _, pk = world
    norm = ex.tensor_norm(dc.identity_norm(), "cpu")
    prior = ex.prior_model(1.0, 8, "cpu")
    attention = ex.greedy(prior, norm, pk)
    assert (ex.greedy(prior, norm, pk, rule=ex.salient_rule(0.5)) == attention).all()      # never all three salient
    widest = ex.greedy(prior, norm, pk, rule=ex.salient_rule(0.0))                          # always drop the middle
    assert widest.tolist() == [[0, ep["rec"]["query"] - 4] for ep in eps]


def test_calibration_and_training_run(world):
    assets, eps, tables, pk = world
    alpha, record = ex.calibrate_alpha(pk, "cpu", grid=(1, 4, 64), tolerance=1.10)
    ratios = record["soft_over_greedy"]
    assert alpha in (1.0, 4.0, 64.0) and abs(ratios["64"] - 1) < abs(ratios["1"] - 1) + 1e-9
    dev = lambda kept: np.mean([tables[ep["rec"]["id"]].mean(0)[a, b] for ep, (a, b) in zip(eps, kept)])
    scale = record["greedy_attention"]
    norm, final, best, history = ex.train(pk, pk, dev, 17, "cpu", alpha, scale, epochs=6, batch=5, lr=3e-3,
                                          width=16, log=lambda m: None)
    assert len(history) == 7 and history[0]["fit_soft"] is None and best["epoch"] in range(7)
    assert history[-1]["fit_soft"] < history[1]["fit_soft"]          # the exact soft risk goes down on the fit episodes
    assert history[0]["dev_greedy"] == pytest.approx(dev(ex.greedy(ex.prior_model(alpha, 16, "cpu"),
                                                                    ex.tensor_norm(dc.identity_norm(), "cpu"), pk)))
    model = ex.load_state(final, 16, "cpu")
    assert ex.greedy(model, ex.tensor_norm(norm, "cpu"), pk).shape == (len(eps), 2)


def random_stat_scorer(frames, seed=0, width=16):
    torch.manual_seed(seed)
    model = ex.StatScorer(width, frames=frames)
    with torch.no_grad():
        torch.nn.init.normal_(model.stats[-1].weight, std=0.5)
        if frames:
            torch.nn.init.normal_(model.head[-1].weight, std=0.5)
        model.alpha.fill_(2.0)
    return model.eval()


def test_pool_statistics_match_the_plain_python_reference(world):
    assets, eps, _, pk = world
    rng = np.random.default_rng(2)
    for e, ep in enumerate(eps):
        a = int(rng.integers(2, ep["rec"]["query"] - 3))
        I, J = pk.tri[a]
        got = ex.pool_statistics(ex._pool_salience(pk, torch.tensor([e]), a, I, J, False), J - I, a - J)[0]
        assert got.shape == (len(I), ex.STAT_DIM)
        for s in rng.choice(len(I), min(4, len(I)), replace=False):
            pool = (int(I[s]), int(J[s]), a)
            want = ex.pool_statistics_reference(dc.salience(assets, ep, a + 4, pool), pool)
            np.testing.assert_allclose(got[s].numpy(), want, rtol=1e-9, atol=1e-12)
    stats = ex.pool_statistics_reference([0.5, 0.25, 0.0], (2, 5, 9))
    np.testing.assert_allclose(stats, [0.5, 0.25, 0.0, np.log(0.5), np.log(0.25), np.log(ex.STAT_FLOOR), 3, 4,
                                       np.log(4), np.log(5)])


@pytest.mark.parametrize("frames", [False, True])
def test_stat_scorer_step_zero_is_attention_and_its_paths_agree(world, frames):
    assets, eps, tables, pk = world
    norm = ex.fit_normalization(pk, stats=True)
    tnorm = ex.tensor_norm(norm, "cpu")
    assert norm["stats_mean"].shape == (ex.STAT_DIM,) and (norm["stats_std"] > 0).all()
    attention = ex.greedy(ex.prior_model(1.0, 8, "cpu"), ex.tensor_norm(dc.identity_norm(), "cpu"), pk)
    untrained = ex.StatScorer(16, frames=frames).eval()
    assert (ex.greedy(untrained, tnorm, pk) == attention).all()
    assert (ex.greedy(untrained, ex.tensor_norm(ex.identity_norm(), "cpu"), pk) == attention).all()
    model, rng = random_stat_scorer(frames, seed=3), np.random.default_rng(4)
    for e, ep in enumerate(eps):
        for _ in range(4):
            a = int(rng.integers(2, ep["rec"]["query"] - 3))
            i, j = sorted(rng.choice(a, 2, replace=False).tolist())
            want = ex.single_state_logits(assets, ep, a + 4, (i, j, a), model, norm, "cpu")
            with torch.inference_mode():
                rows = torch.tensor([e])
                full, _ = ex.stage_logits(model, tnorm, pk, rows, a)
                one, _ = ex.stage_logits(model, tnorm, pk, rows, a, torch.tensor([[i]]), torch.tensor([[j]]))
            torch.testing.assert_close(full[0, pk.pos[a][i, j]], want, atol=2e-4, rtol=1e-4)
            torch.testing.assert_close(one[0, 0], want, atol=2e-4, rtol=1e-4)
    kept = ex.greedy(model, tnorm, pk)
    assert kept.tolist() == ex.reference_rollout(assets, eps, model, norm, "cpu")
    assert (kept != attention).any()                                   # the learned part changes decisions
    soft = ex.mean_risk(model, tnorm, pk)
    for e in np.argsort([ep["rec"]["query"] for ep in eps])[:3]:
        want = ex.brute_force(assets, eps[e], tables[eps[e]["rec"]["id"]], model, norm, "cpu")
        assert soft[e] == pytest.approx(want, rel=2e-4)


@pytest.mark.parametrize("frames", [False, True])
def test_stat_scorer_trains(world, frames):
    assets, eps, tables, pk = world
    dev = lambda kept: np.mean([tables[ep["rec"]["id"]].mean(0)[a, b] for ep, (a, b) in zip(eps, kept)])
    make = lambda: ex.StatScorer(16, frames=frames)
    scale = float(ex.mean_risk(ex.prior_model(1.0, 8, "cpu"), ex.tensor_norm(dc.identity_norm(), "cpu"), pk, hard=True).mean())
    norm, final, best, history = ex.train(pk, pk, dev, 17, "cpu", 1.0, scale, epochs=6, batch=5, lr=3e-3, width=16,
                                          log=lambda m: None, make=make)
    assert "stats_mean" in norm and len(history) == 7 and history[-1]["fit_soft"] < history[1]["fit_soft"]
    assert history[0]["dev_greedy"] == pytest.approx(dev(ex.greedy(ex.prior_model(1.0, 8, "cpu"),
                                                                    ex.tensor_norm(dc.identity_norm(), "cpu"), pk)))
    model = ex.load_state(final, 16, "cpu", make)
    assert set(final) == set(make().state_dict()) and ex.greedy(model, ex.tensor_norm(norm, "cpu"), pk).shape == (len(eps), 2)
    with pytest.raises(RuntimeError):
        ex.load_state(final, 16, "cpu")                                # not ScorerV2's weights


def load_script(relative="train_scorer/motion_v2_exact_risk.py"):
    import importlib.util
    from pathlib import Path
    path = Path(__file__).resolve().parents[2] / "scripts" / relative
    spec = importlib.util.spec_from_file_location("script_" + path.parent.name + "_" + path.stem, path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    return script


def test_preflight_reads_no_holdout_or_check_scene():
    ranges = {"fit": range(0, 512), "dev": range(512, 608), "holdout": range(608, 704), "check": range(704, 800),
              "extra": range(800, 1824)}
    parts = load_script().preflight_pairs(ranges)
    chosen = [i for part in parts.values() for i in part]
    assert len(chosen) == len(set(chosen)) and all(i % 6 in (0, 1) for i in chosen)
    assert not set(chosen) & (set(ranges["holdout"]) | set(ranges["check"]))
    assert set(parts["fit"]) <= set(ranges["fit"]) and set(parts["dev"]) <= set(ranges["dev"])
    assert all(set(parts[k]) <= set(ranges["extra"]) for k in ("holdout", "check", "extra"))
    assert [len(parts[k]) for k in ("fit", "dev", "holdout", "check", "extra")] == [172, 32, 32, 32, 276]
    # version 4: check2 is the top of the unseen scenes, the reserve below it supplies every stand-in
    ranges.update(extra=range(800, 1312), check2=range(1312, 1824))
    parts = load_script().preflight_pairs(ranges)
    chosen = [i for part in parts.values() for i in part]
    assert len(chosen) == len(set(chosen)) and max(chosen) < 1312 and list(parts) == list(ranges)
    assert not set(chosen) & (set(ranges["holdout"]) | set(ranges["check"]) | set(ranges["check2"]))
    assert [len(parts[k]) for k in ("fit", "dev", "holdout", "check", "check2")] == [172, 32, 32, 32, 32]


def test_experiment_script_runs_end_to_end(tmp_path):
    script = load_script()
    assets, rng = FakeAssets(), np.random.default_rng(11)
    eps = []
    for i in range(16):
        ep = raw_episode(i, assets, rng, split="fresh")
        frames = len(ep["z"])
        visible = np.ones(frames, bool)
        ep["meta"].update(visible=visible, t_c=np.int64(3), end=np.int64(8),
                          sufficient=visible & (np.arange(frames) >= 3) & (np.arange(frames) <= 8))
        eps.append(ep)
    tables = {ep["rec"]["id"]: dc.pair_table(assets, ep) for ep in eps}
    parts = {"fit": eps[:6], "dev": eps[6:10], "holdout": eps[10:12], "check": eps[12:14], "extra": eps[14:]}
    cfg = {"rule_thresholds": [0.1, 0.3], "alpha_grid": [1, 4], "alpha_tolerance": 1.1, "seeds": [17], "width": 16,
           "epochs": 2, "batch_episodes": 4, "lr": 1e-3, "weight_decay": 0.01}
    summary, arrays = script.run(assets, parts, tables, cfg, "cpu", tmp_path, lambda m: None)
    assert set(summary["arms"]) == {"fit512", "fit1536"} and summary["arms"]["fit1536"]["fit_episodes"] == 8
    for arm in summary["arms"].values():
        assert arm["last"]["check"]["minus_attention"]["pairs"] == 1 and len(arm["histories"]["17"]) == 3
    controls = summary["controls"]["check"]
    assert controls["cue_pair"]["is_cue_pair"] == 1.0 and controls["cue_pair"]["frames_apart"] == 5.0
    assert controls["best_pair_after_the_fact"]["mean"] <= min(v["mean"] for v in controls.values())
    assert arrays["fit512/last/dev"].shape == (1, 4, 2) and (tmp_path / "fit512_seed17.pt").exists()


def fake_fresh_world(tmp_path, monkeypatch, block):
    """main() with the frozen assets and the fresh scenes replaced by synthetic ones (54 scene pairs). Returns
    run(name, folder, *flags) -> (record, saved checkpoint names), the list of index rewrites, and the config path."""
    import json
    import sys
    import yaml
    from bounded_memory.environments.motion_v2 import fresh, frozen
    script = load_script()
    assets, rng = FakeAssets(), np.random.default_rng(13)
    root, folder = tmp_path / "scenes", tmp_path / "tables"
    (root / "features" / "episodes").mkdir(parents=True)
    folder.mkdir()
    episodes, index_writes = {}, []
    for i in range(2 * 54):
        ep = raw_episode(i, assets, rng, split="fresh")
        visible = np.ones(len(ep["z"]), bool)
        ep["meta"].update(visible=visible, t_c=np.int64(3), end=np.int64(8),
                          sufficient=visible & (np.arange(len(visible)) >= 3) & (np.arange(len(visible)) <= 8))
        ep["rec"]["scene_index"] = i // 2
        np.save(folder / f"{ep['rec']['id']}.npy", dc.pair_table(assets, ep))
        (root / "features" / "episodes" / f"{ep['rec']['id']}.npz").touch()
        episodes[ep["rec"]["id"]] = ep
    monkeypatch.setattr(fresh, "records", lambda root: [ep["rec"] for ep in episodes.values()])
    monkeypatch.setattr(fresh, "episode", lambda assets, root, rec: dict(episodes[rec["id"]]))
    monkeypatch.setattr(fresh, "encode", lambda *args, **kwargs: index_writes.append(len(args[2])))
    monkeypatch.setattr(frozen.Paths, "from_config", classmethod(lambda cls, block: None))
    monkeypatch.setattr(frozen, "verify", lambda paths, intervals: {"step2": {"checked": 3, "ok": True}})
    monkeypatch.setattr(frozen, "load", lambda paths, device: assets)
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({
        "environment": "motion_v2", "assets": {},
        "fresh": {"root": str(root), "tables": str(folder), "fit_pairs": 12, "dev_pairs": 6, "holdout_pairs": 6},
        "exact_risk": {"seeds": [17, 29], "epochs": 1, "batch_episodes": 8, "lr": 1e-3, "weight_decay": 0.01, "width": 16,
                       "alpha_grid": [1, 4], "alpha_tolerance": 1.1, "rule_thresholds": [0.1, 0.3], **block}}))

    def run(name, folder, *flags):
        out = tmp_path / folder                               # does not exist yet, as on the cluster
        monkeypatch.setattr(sys, "argv", ["script", "--config", str(config), "--seed", "0", "--out", str(out),
                                          "--checkpoints", str(out / "checkpoints"), *flags])
        script.main()
        assert (out / f"{name}_losses.npz").exists()
        return json.loads((out / f"{name}_seed0.json").read_text()), sorted(f.name for f in (out / "checkpoints").iterdir())

    return script, run, index_writes, config


def test_script_main_as_a_dry_run_and_in_full(tmp_path, monkeypatch):
    """Version 3's arms: fit 12 scene pairs, dev 6, holdout 6, check 6, extra 24."""
    import sys
    script, run, index_writes, config = fake_fresh_world(tmp_path, monkeypatch, {"check_pairs": 6, "extra_fit_pairs": 24})
    dry, saved = run("exact_risk_preflight", "dry", "--preflight")
    assert index_writes == [] and "reproduction" not in dry and "not a measurement" in dry["info"]["preflight"]
    assert {k: v["episodes"] for k, v in dry["splits"].items()} == {"fit": 8, "dev": 4, "holdout": 4, "check": 4, "extra": 8}
    assert dry["ranges"]["check"] == {"scene_pairs": 2, "first": 36, "last": 37}          # extra fit scenes, not 24-29
    assert saved == ["fit1536_seed17.pt", "fit512_seed17.pt"] and len(dry["arms"]["fit512"]["histories"]["17"]) == 3
    full, saved = run("exact_risk", "full")
    assert index_writes == [108] and full["ranges"]["check"] == [24, 30] and full["splits"]["extra"]["episodes"] == 48
    assert len(saved) == 4 and full["arms"]["fit1536"]["fit_episodes"] == 72 and "stat_checks" not in full
    # one arm and one seed per job, put together by scripts/aggregate_results/motion_v2_exact_risk.py
    for arm in ("fit512", "fit1536"):
        for seed in (17, 29):
            part, saved = run("exact_risk", f"parts/{arm}_seed{seed}", "--arms", arm, "--seeds", str(seed))
            assert saved == [f"{arm}_seed{seed}.pt"] and list(part["arms"]) == [arm]
            assert ("extra" in part["splits"]) == (arm == "fit1536")
    assert index_writes == [108, 60, 60, 108, 108]
    combined = load_script("aggregate_results/motion_v2_exact_risk.py").combine(tmp_path / "parts")
    for arm in ("fit512", "fit1536"):
        for key in ("last", "dev_selected", "histories", "selected_epochs", "fit_episodes", "inputs"):
            assert combined["arms"][arm][key] == full["arms"][arm][key], (arm, key)     # exactly the joint run
        assert combined["arms"][arm]["inputs"] == "frames" and "minus_hand_rule" in combined["arms"][arm]["last"]["check"]
    for key in ("controls", "software_checks", "salient_rule", "calibration", "splits", "ranges"):
        assert combined[key] == full[key], key
    for flags in (["--seeds", "5"], ["--arms", "fit512,nonsense"]):
        with pytest.raises(SystemExit):
            monkeypatch.setattr(sys, "argv", ["script", "--config", str(config), "--seed", "0", "--out", str(tmp_path / "x"),
                                              "--checkpoints", str(tmp_path / "x"), *flags])
            script.main()


def test_script_main_with_the_statistics_arms(tmp_path, monkeypatch):
    """Version 4's arms: fit 12 scene pairs, dev 6, holdout 6, check 6, a reserve of 18 and check2 48-53."""
    script, run, index_writes, _ = fake_fresh_world(
        tmp_path, monkeypatch, {"arms": ["stats", "frames_stats"], "check_pairs": 6, "extra_fit_pairs": 18, "check2": [48, 54]})
    dry, saved = run("exact_risk_preflight", "dry", "--preflight", "--arms", "stats", "--preflight-epochs", "3")
    assert index_writes == [] and "reproduction" not in dry and saved == ["stats_seed17.pt"]
    assert {k: v["episodes"] for k, v in dry["splits"].items()} == {"fit": 8, "dev": 4, "holdout": 4, "check": 4, "check2": 4}
    assert dry["ranges"]["check2"] == {"scene_pairs": 2, "first": 42, "last": 43}          # from the reserve, not 48-53
    assert len(dry["arms"]["stats"]["histories"]["17"]) == 4 and dry["arms"]["stats"]["inputs"] == "stats"
    full, saved = run("exact_risk", "full")
    assert index_writes == [72] and full["ranges"] == {"fit": [0, 12], "dev": [12, 18], "holdout": [18, 24],
                                                        "check": [24, 30], "check2": [48, 54]}
    assert saved == [f"{arm}_seed{seed}.pt" for arm in ("frames_stats", "stats") for seed in (17, 29)]
    assert full["splits"]["check2"] == {"episodes": 12, "scene_pairs": 6}
    for name in ("stats", "frames_stats"):
        assert full["stat_checks"][name]["untrained_pairs_differing_from_attention"] == 0
        arm = full["arms"][name]
        assert arm["inputs"] == {"stats": "stats", "frames_stats": "frames+stats"}[name] and arm["fit_episodes"] == 24
        assert arm["last"]["check2"]["minus_attention"]["pairs"] == 6 == arm["last"]["check2"]["minus_hand_rule"]["pairs"]
    for arm in ("stats", "frames_stats"):
        for seed in (17, 29):
            part, saved = run("exact_risk", f"parts/{arm}_seed{seed}", "--arms", arm, "--seeds", str(seed))
            assert saved == [f"{arm}_seed{seed}.pt"] and list(part["arms"]) == [arm] and "extra" not in part["splits"]
    combined = load_script("aggregate_results/motion_v2_exact_risk.py").combine(tmp_path / "parts")
    for arm in ("stats", "frames_stats"):
        for key in ("last", "dev_selected", "histories", "selected_epochs", "fit_episodes", "inputs"):
            assert combined["arms"][arm][key] == full["arms"][arm][key], (arm, key)     # exactly the joint run
    for key in ("controls", "software_checks", "stat_checks", "salient_rule", "calibration", "splits", "ranges"):
        assert combined[key] == full[key], key
    with pytest.raises(SystemExit):                            # an arm that trains on the reserve would overlap check2
        fake_fresh_world(tmp_path / "overlap", monkeypatch, {"arms": ["fit1536"], "check_pairs": 6, "extra_fit_pairs": 24,
                                                             "check2": [48, 54]})[1]("exact_risk", "full")


def test_script_scores_saved_weights_on_scenes_they_never_saw(tmp_path, monkeypatch):
    """--score-checkpoints: version 3's fit512 weights under version 4's config, which adds check2. Nothing is trained."""
    import json
    import shutil
    import sys
    _, run, _, _ = fake_fresh_world(tmp_path / "v3", monkeypatch, {"check_pairs": 6, "extra_fit_pairs": 24})
    trained, _ = run("exact_risk", "full")
    weights = tmp_path / "v3" / "full" / "checkpoints"
    script, _, _, config = fake_fresh_world(
        tmp_path / "v4", monkeypatch, {"arms": ["stats", "frames_stats"], "check_pairs": 6, "extra_fit_pairs": 18, "check2": [48, 54]})

    def score(out, folder, *flags):
        monkeypatch.setattr(sys, "argv", ["script", "--config", str(config), "--seed", "0", "--out", str(out), "--checkpoints",
                                          str(out / "checkpoints"), "--arms", "fit512", "--score-checkpoints", str(folder), *flags])
        script.main()

    out = tmp_path / "v4" / "rescored"
    score(out, weights)
    rescored = json.loads((out / "exact_risk_rescored_seed0.json").read_text())
    assert not (out / "checkpoints").exists() and "nothing is trained" in rescored["info"]["rescored"]
    arm, before = rescored["arms"]["fit512"], trained["arms"]["fit512"]
    assert arm["histories"] == {"17": [], "29": []} and arm["selected_epochs"] == before["selected_epochs"]
    for which in ("last", "dev_selected"):
        for split in ("fit", "dev", "holdout", "check"):               # scored by both runs: the trained run's numbers
            assert arm[which][split] == before[which][split], (which, split)
        assert arm[which]["check2"]["minus_attention"]["pairs"] == 6    # scored only here
    with np.load(out / "exact_risk_rescored_losses.npz") as f:
        assert f["fit512__last__check2"].shape == (2, 12, 2)
    # a file that holds another arm's weights is refused
    wrong = tmp_path / "wrong"
    wrong.mkdir()
    shutil.copy(weights / "fit1536_seed17.pt", wrong / "fit512_seed17.pt")
    with pytest.raises(SystemExit, match="holds"):
        score(tmp_path / "v4" / "refused", wrong, "--seeds", "17")
    with pytest.raises(SystemExit, match="dry run"):                    # a dry run trains; it has no weights to score
        score(tmp_path / "v4" / "both", weights, "--preflight")
