"""Small deterministic checks of the matched decision and observation interfaces."""
import unittest
import numpy as np

from scripts.aggregate_results import physical_fetch_controls as C
from scripts.aggregate_results import physical_fetch_load as L
from scripts.aggregate_results import physical_fetch_dispatch as D
from scripts.aggregate_results import physical_fetch_variable as V


class QualificationTest(unittest.TestCase):
    def test_decompose_information(self):
        s = np.zeros((2, 3, 3, 16, 3), bool)
        s[:, :, :, 7, 0] = True
        for i in range(3):
            s[:, :, i, i, 1] = True
            s[:, i, :, i, 2] = True
        v = L.factors(s.reshape(2, 9, 16, 3))
        np.testing.assert_allclose(v['mass_gain'], 2/9)
        np.testing.assert_allclose(v['track_gain'], 2/9)
        np.testing.assert_allclose(v['joint_gain'], 4/9)
        np.testing.assert_allclose(v['joint_no_common'], 2/3)
        np.testing.assert_allclose(v['joint_gain'], v['ceiling']-v['best_common'])

    def test_tied_actions(self):
        s = np.zeros((1, 9, 16, 2), bool)
        s[0, np.arange(9), np.arange(9), 0] = True
        s[0, :, 12, 0] = True
        m = L.factors(s)
        self.assertEqual(m['joint_no_common'][0], 0.)
        self.assertEqual(m['joint_gain'][0], 0.)
        self.assertGreater(m['mass_changed'][0], 0.)

    def test_sensor_bits(self):
        dx = np.arange(9*16).reshape(1, 9, 16)/1000
        end = np.zeros((1, 9, 16, 6))
        end[..., 1] = np.where(np.arange(16)%2, .1, -.1)
        a = dict(end=end, dx=dx, recent=np.zeros((1, 9, 6)),
                 sequence=np.arange(16)[None], success=np.zeros((1, 9, 16, 15), bool))
        b, x, _ = L.inputs(a, a, True)
        b0, x0, _ = L.inputs(a, a, False)
        self.assertEqual(x.dtype, np.uint8)
        np.testing.assert_array_equal(b//2, b0//2)
        np.testing.assert_array_equal(x//2, x0//2)
        np.testing.assert_array_equal(x//16, np.tile(np.arange(8), (9, 1)))
        np.testing.assert_array_equal(x%2, np.tile(np.arange(8)%2, (9, 1)))

    def test_reference_is_irreversible(self):
        rng = np.random.default_rng(111)
        model = L.Forecast(rng.integers(16, size=(40, 16)), rng.random((40, 16, 15)))
        x = rng.integers(16, size=(24, 8))+16*np.arange(8)
        x = x.astype(np.uint8)
        for early in [False, True]:
            _, past = C.reference(model, x[:, :2], early)
            for k in range(3, 9):
                _, mem = C.reference(model, x[:, :k], early)
                current = x[:, k-1].repeat(15 if early else 1)
                opts = np.column_stack([past, current])
                self.assertTrue((mem[:, :, None] == opts[:, None]).any(2).all())
                self.assertEqual(mem.nbytes, 2*len(mem))
                past = mem

    def test_order_packing(self):
        rng = np.random.default_rng(111)
        raw = dict(seed=np.arange(16), dx=rng.uniform(.1, .65, (16, 6, 16)),
                   violation=np.zeros((16, 6, 16), bool))
        x, y = D.order(raw, False, 11, 50)
        np.testing.assert_array_equal(np.sort(x//32, axis=1), np.tile(np.arange(8), (48, 1)))
        self.assertEqual(y.shape, (48, 16, 5))
        for condition in ('mixed', 'strong', 'weak'):
            z, w = V.order(raw, raw, False, 50, condition)
            np.testing.assert_array_equal(w, y)
            np.testing.assert_array_equal(z//32, x//32)
            if condition != 'mixed':
                self.assertTrue(((z//16)%2==int(condition=='strong')).all())

    def test_projected_dispatch(self):
        rng = np.random.default_rng(111)
        bank = dict(dx=rng.uniform(.13, .54, (16, 6, 16)),
                    violation=np.zeros((16, 6, 16), bool), seed=np.arange(16))
        model = D.Model(bank, 11, 50)
        x, _ = D.order(bank, False, 11, 50)
        p = model.compress(x)
        np.testing.assert_array_equal(p-33, model.code[np.sort(x, axis=1)%32])
        np.testing.assert_allclose(model.predict(x), model.predict(x[:, ::-1]))
        np.testing.assert_allclose(model.table, model.table.transpose(1, 0, 2)[:, :, ::-1], atol=1.e-13)
        self.assertTrue(np.all(p>=33) and np.all(p<37))


if __name__ == '__main__':
    unittest.main()
