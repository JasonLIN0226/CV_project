import numpy as np

from scripts.evaluate import physical_friction as f


def test_same_image_different_contact():
    images = []
    for i, (_, friction) in enumerate(f.STATES):
        env = f.make_env(i, 1472)
        try:
            f.q.sim.place(env, [233, 80], [256, 250], .1)
            images.append(env.get_obs())
            assert all(s.friction == friction for s in env.block.shapes)
            assert all(s.friction == 1 for s in env.agent.shapes)
        finally:
            env.close()
    assert all(np.array_equal(im, images[0]) for im in images)
    plan = dict(candidate_offsets_px=np.linspace(-54, 54, 16), action_steps=32)
    cmd = np.array([233., 80.])
    menus = f.menus(images[0], cmd, plan)
    assert menus.shape == (2, 16, 32, 2)
    np.testing.assert_allclose(menus[1], f.q.candidate_actions(images[0], cmd, plan))
    for paths in menus:
        np.testing.assert_allclose(np.linalg.norm(np.diff(paths[:, 11:], axis=1), axis=-1), 6.)
        assert np.unique(paths[:, -1], axis=0).shape[0] == 16


def test_friction_value_conditioned_on_mass():
    scores = np.zeros((2, 6, 16, 5))
    for i in range(6):
        scores[:, i, i % 2] = 1
    rows = [dict(success=scores, factual=i, commands=np.zeros((4, 2)),
                 requested=np.ones((2, 16)), branches=np.zeros((2, 6, 16, 7))) for i in range(6)]
    info = f.physical_value(rows, 0)
    assert info["friction_given_cog"][0] == .5
    assert info["cog_given_friction"][0] == 0.
    assert info["all_gain"][0] == .5
