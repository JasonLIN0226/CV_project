from unittest.mock import patch

import numpy as np

from scripts.evaluate import physical_restitution as r


def test_same_geometry_and_original_mechanics():
    images = []
    for i, (cog, e) in enumerate(r.STATES):
        native = r.multi.make_env(2*(i//2), 1472)
        try:
            original = r.mechanics(native)
        finally:
            native.close()
        env = r.make_env(i, 1472)
        try:
            assert r.mechanics(env) == original
            assert tuple(env.block.center_of_gravity) == r.q.sim.COG_CLASSES[cog]
            assert all(s.elasticity == 1 for s in env.agent.shapes)
            assert all(s.elasticity == e for s in env.block.shapes)
            r.q.sim.place(env, [233, 80], [256, 250], .1)
            images.append(env.get_obs())
        finally:
            env.close()
    assert all(np.array_equal(im, images[0]) for im in images)
    assert r.menus is r.screen.menus and r.MENUS == ("oblique", "straight")


def test_solver_contacts():
    rows = r.verify_contacts()
    assert [(d["cog"], d["restitution"]) for d in rows] == r.STATES
    for low, high in zip(rows[::2], rows[1::2]):
        assert low["contact_friction"] == high["contact_friction"]
        assert low["defaults"] == high["defaults"]


def test_first_jointly_eligible_seeds_before_branching():
    class Pool:
        def map(self, fn, jobs):
            assert fn is r.collect
            return [seed not in (100, 102, 103) for seed, _, _ in jobs]

    for workers in (1, 3, 12):
        result = r.select(Pool(), workers, None, None, 100, 3, 110)
        assert result == dict(seeds=[101, 104, 105], rejected=[100, 102, 103])


def test_reuse_unchanged_screen_with_scoped_factory():
    original = r.screen.make_env

    def check(job):
        assert r.screen.make_env is r.make_env
        return job

    with patch.object(r.screen, "collect", check), patch.object(r.screen, "branch", check):
        assert r.collect(1) == 1
        assert r.branch(2) == 2
    assert r.screen.make_env is original


def test_uniform_intervention_separate_from_factual_choices_and_ties():
    rows = []
    for factual in range(6):
        success = np.zeros((2, 6, 16, 5), dtype=bool)
        for i in range(6):
            success[:, i, i % 2] = True
        success[1, :, 2] = True
        rows.append(dict(success=success, factual=factual, commands=np.zeros((4, 2)),
                         requested=np.ones((2, 16)), branches=np.zeros((2, 6, 16, 7))))
    oblique = r.physical_value(rows, 0)
    assert oblique["restitution_given_cog"][0] == .5
    assert oblique["cog_given_restitution"][0] == 0
    assert oblique["all_gain"][0] == .5
    assert oblique["factual_ceiling"][0] == 1.
    assert oblique["no_shared_optimum"][0] == 1.
    straight = r.physical_value(rows, 1)
    assert straight["all_gain"][0] == straight["no_shared_optimum"][0] == 0.
