import numpy as np

from scripts.evaluate import physical_qualification as q


def test_rotation_modulo_and_violation():
    err, success = q.score_turn([355., 0., -5.], [False, True, False],
                                {"goals_degrees": [0, -5], "tolerance_degrees": 4})
    np.testing.assert_allclose(err, [[5, 0], [0, 5], [5, 0]])
    np.testing.assert_array_equal(success, [[0, 1], [0, 0], [0, 1]])


def test_no_shared_vs_tied_optimum():
    outcomes = np.zeros((2, 3, 16, 5))
    for i in range(3):
        outcomes[:, i, i, :3] = 1.
    outcomes[1, :, 10, :] = 1.
    state, pooled, gain = q.state_gains(outcomes)
    np.testing.assert_allclose(gain, [[2/3, 2/3, 2/3, 0, 0], [0]*5])
    np.testing.assert_allclose(state[0], [1, 1, 1, 0, 0])
    np.testing.assert_allclose(pooled[1], [1]*5)


def test_pose_from_rgb_and_candidate_set():
    env = q.sim.make_env(q.sim.COG_CLASSES["center"])
    env.reset(seed=12)
    for a in np.linspace(-np.pi, np.pi, 16, endpoint=False):
        q.sim.place(env, (39, 54), (247, 231), a)
        obs = env.get_obs()
        x, y, angle = q.pixel_pose(obs)
        assert np.linalg.norm([x-247, y-231]) < 8
        assert abs(q.sim.wrap(angle-a)) < np.radians(8)
        plans = dict(candidate_offsets_px=np.linspace(-54, 54, 16), action_steps=32)
        seq = q.candidate_actions(obs, np.array([175, 180]), plans)
        assert seq.shape == (16, 32, 2)
        assert np.unique(seq[:, -1, :], axis=0).shape == (16, 2)
    env.close()
def test_station_records_ignore_query_frames():
    from scripts.evaluate import physical_qualification_stations as stations
    rng = np.random.default_rng(480)
    p = np.cumsum(rng.standard_normal((200, 3)), axis=0)
    a = rng.uniform(0., 200., (199, 2))
    f, b = p.copy(), a.copy()
    f[-4:] += 20.
    b[-4:] += 10.
    for arm in (*stations.SINGLE, *stations.DOUBLE):
        left = stations.slots(p, a, arm, np.random.default_rng(17))
        right = stations.slots(f, b, arm, np.random.default_rng(17))
        np.testing.assert_array_equal(left, right)
        assert left.nbytes == (24 if arm in stations.SINGLE else 48)
    for half in [False, True]:
        h = stations.streamed(p, a, half)
        np.testing.assert_array_equal(h, stations.streamed(f, b, half))
        assert h.nbytes == 32


def test_station_menu_and_exact_product_average():
    from scripts.evaluate import physical_qualification_stations as stations
    rng = np.random.default_rng(17)
    data = {arm: rng.integers(0, 16, (36, 5)) for arm in ("empty", *stations.SINGLE, *stations.DOUBLE)}
    menu = stations.menu(data)
    global_fifo = stations.paired(menu["global_fifo"])
    np.testing.assert_array_equal(global_fifo[:, 0], stations.paired(data["empty"])[:, 0])
    np.testing.assert_array_equal(global_fifo[:, 1], stations.paired(data["double_fifo"])[:, 1])
    expanded = np.array([[global_fifo[:, 0, j], global_fifo[:, 1, k]] for j in range(6) for k in range(6)])
    np.testing.assert_allclose(global_fifo.mean((1, 2, 3)), expanded.mean((0, 1, 3)))
