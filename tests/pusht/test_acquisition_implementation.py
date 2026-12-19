"""CPU-only synthetic checks of the paired PushT implementation contrast."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from scripts.aggregate_results import acquisition_implementation as I

M, H = I.M, I.H


def scores(delta):
    def row(x):
        return dict(terminal=x.tolist(), early=[1.]*96, mixed=((x+1.)/2).tolist(),
                    kept=[[0, 1]]*96, stochastic=[1.]*96)
    return {M.OBS: row(1.+np.broadcast_to(delta, 96)), M.IMIT: row(np.ones(96))}


class ImplementationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        for module, name in ((H, "LEARNED"), (M.T, "OUT")):
            mock = patch.object(module, name, Path(tmp.name)/name)
            mock.start()
            self.addCleanup(mock.stop)
            (getattr(module, name)/"v5c").mkdir(parents=True)
        (H.LEARNED/"protocol.md").write_text("design")

    def test_paired_interaction_and_seed_order(self):
        families = np.repeat(np.arange(32), 3)
        pairs = [(scores(families/80), scores(families/40+s/10)) for s in (2, 1, 0)]
        result = I.compare(pairs)
        row = result["mixed"]["interaction"]
        expected = np.arange(32)/160+.05
        np.testing.assert_allclose(row["by_family"], expected)
        np.testing.assert_allclose(row["by_seed"], 15.5/160+np.array([.1, .05, 0.]))
        draws = np.random.default_rng(65433).integers(0, 32, (20000, 32))
        np.testing.assert_allclose([row["lo"], row["hi"]], np.quantile(expected[draws].mean(1), [.025, .975]))
        self.assertAlmostEqual(result["terminal"]["interaction"]["diff"], 2*row["diff"])
        self.assertEqual(result["early"]["interaction"]["diff"], 0.)
        common = scores(families/40)
        self.assertEqual(I.compare([(common, common)])["mixed"]["interaction"]["hi"], 0.)

    def test_coverage_and_preservation(self):
        for root in (M.T.OUT, H.LEARNED):
            for s in (29, 43):
                (root/"v5c"/f"targets_{s}.json").touch()
        (M.T.OUT/"v5c/targets_17.json").touch()
        I.matched("v5c", [43, 29])
        for wrong in ([], [29], [29, 29, 43], [29, 43, 17]):
            with self.assertRaises(ValueError):
                I.matched("v5c", wrong)
        checks = dict(final_pair_changes={k: 5 for k in I.ARMS}, h200_torch="A", mac_torch="B",
                      max_final_error=0.)
        data = dict(version="v5c", seed_pairs=[[29, 127], [43, 149]], checks=[checks]*2,
                    results=I.compare([(scores(.1), scores(.2))]*2))
        with patch.object(I, "analyze", return_value=data):
            I.write("v5c", [29, 43])
            self.assertIn("Interim", (M.T.OUT/"implementation_v5c_2.md").read_text())
            self.assertEqual(H.read(M.T.OUT/"implementation_v5c_2.json"), data)
            with self.assertRaises(FileExistsError):
                I.write("v5c", [43, 29])

    def test_unmatched_implementations(self):
        train = dict(queries=138393, input_sha256="training", basis_sha256="basis")
        old = dict(fit=dict(signature=dict(torch="cuda")), development={"split": "validation"})
        ref = dict(origin={"world": "x"}, train=train, code=M.sources())
        arms = {k: dict(updates=1350, parameters=329985, initial_sha256="start", actual_mac=H.MAC,
                        sha256="a"*64, mse=[.1]*30) for k in I.ARMS}
        mac = dict(fit=dict(signature=ref, order_sha256="order", arms=arms))
        wrapper = "scripts/train_scorer/acquisition_learned.py"
        code = {str(Path(f).resolve().relative_to(M.S.ROOT)): H.digest(Path(f))
                for f in [M.T.H.__file__, *M.T.H.sources(), M.S.ROOT/wrapper]}
        sig = dict(version="v5c", seed=29, selector=127, arm="targets", device="NVIDIA H200", torch="cuda",
                   protocol=H.digest(H.LEARNED/"protocol.md"), code=code, world=ref["origin"], train="training",
                   basis="basis", crossover=hashlib.sha256((json.dumps(old["fit"])+"\n").encode()).hexdigest())
        fit = dict(signature=sig, order_sha256="order", arms=arms,
                   observed=dict(pairs=60455316, queries=138393, max_terminal_error=0.),
                   imitation=dict(pairs=60455316, full_reference_calls=138393, pair_checks=138393))
        raw = dict(fit=fit, families=H.FAMILIES, scores=scores(.2), development=old["development"],
                   validation_tables=dict(pairs=1963545, queries=4572, max_terminal_error=0.))
        check = lambda item: I.check_h200("v5c", 29, item, old, mac, np.full(96, 42))
        self.assertEqual(check(raw), raw["scores"])
        for path, change in [(("fit", "order_sha256"), "bad"), (("fit", "signature", "selector"), 113),
                             (("fit", "signature", "world"), {}), (("fit", "signature", "code"), {}),
                             (("fit", "arms", M.OBS, "initial_sha256"), "bad"), (("development",), {}),
                             (("families",), H.FAMILIES[::-1]), (("scores", M.IMIT, "kept"), [[0, 39]]*96),
                             (("scores", M.OBS, "mixed"), [0.]*96)]:
            obj = dest = copy.deepcopy(raw)
            for key in path[:-1]:
                dest = dest[key]
            dest[path[-1]] = change
            with self.subTest(path=path), self.assertRaises(ValueError):
                check(obj)

    def test_replay_decodes_both_horizons(self):
        q = torch.tensor([6, 7])
        val = dict(q=q, actions=torch.zeros(2, 19, 2), p=torch.zeros(2, 8, 128), target=torch.zeros(2, 2, 1))
        val["p"][:, 2, 0] = 4.
        basis = dict(basis=torch.ones(1, 1), offset=torch.tensor([[0.], [2.]]))
        base = lambda x: torch.zeros(2, 2, 1)
        adapter = lambda ctx, slots, mask: slots[:, :, :1]
        x = I.replay(val, basis, (base, adapter), [[0, 1], [1, 2]])
        np.testing.assert_allclose(x, [2., 18.])


if __name__ == "__main__":
    unittest.main()
