"""CPU contract checks on synthetic features. No demonstrations or policy weights."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from scripts.evaluate.native_mem0_window import window_eviction
from scripts.evaluate.native_rmbench_features import eligible_queries
from scripts.train_scorer import native_rmbench_selector as s


def episode(eid, n=121):
    g = torch.Generator().manual_seed(100 + eid)
    image = torch.randn(n, 2048, generator=g).bfloat16()
    return dict(episode_id=eid, split="dev" if eid % 5 == 4 else "train", task=s.TASKS[eid//50],
                image=image, text=torch.zeros_like(image), state=torch.zeros(n, 16),
                action=torch.zeros(n, 16), queries=eligible_queries(n), instruction="global",
                provenance=dict(demo_sha256="0"*64, dtype=str(image.dtype)))


@torch.inference_mode()
def late_cost(rows, t, kept):
    if not (kept.shape == (len(rows), 30) and (kept[:, 1:] > kept[:, :-1]).all()
            and (kept[:, -1] <= t+30).all() and ((t+31) % 30 == 0).all()):
        raise AssertionError("Noncausal query or illegal memory")
    return torch.where(t == 59, kept.float().mean(1)/90, 0.)


class TestM1Selector(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_schedule_split_and_provenance(self):
        self.assertEqual(s.queries(90), [])
        self.assertEqual(s.queries(91), [60])
        self.assertEqual(s.queries(120), [60])
        self.assertEqual(s.queries(121), [60, 90])
        demo = episode(4)
        s.validate(demo, 4, demo["provenance"])
        for change in (dict(queries=[30, 60, 90]), dict(split="test"), dict(split="train"),
                       dict(task=s.TASKS[-1]), dict(action=torch.zeros(121, 14))):
            with self.assertRaises(ValueError):
                s.validate({**demo, **change}, 4, demo["provenance"])
        with self.assertRaises(ValueError):
            s.validate(demo, 4, {"source": "changed"})

    def test_later_loss_credits_every_past_write_without_target_access(self):
        net = s.initialize(17, "cpu")
        demos = [episode(0), episode(1)]
        def sample():
            return s.sample_batch(net, demos, [1, 0], late_cost, 4, torch.Generator().manual_seed(11))

        result = sample()
        self.assertEqual(result.sampled_queries, 16)
        self.assertEqual(tuple(result.log_prob.shape), (60, 2, 4))
        self.assertGreater(result.returns[-1, 0].std(), 0)
        self.assertTrue(torch.equal(result.returns, result.returns[-1:].expand_as(result.returns)))
        result.loss.mean().backward()
        self.assertGreater(torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True), 0.)
        for demo in demos:
            demo["state"].fill_(8.)
            demo["action"].fill_(-10.)
            demo["text"].fill_(5.)
            demo["image"][60:] *= -1.
        changed = sample()
        self.assertTrue(torch.equal(result.log_prob[:30], changed.log_prob[:30]))
        self.assertFalse(torch.equal(result.log_prob[30:], changed.log_prob[30:]))

    def test_reload_is_stateless_and_matches_actual_hook(self):
        net = s.initialize(17, "cpu")
        image = episode(0)["image"]
        windows, drops = s.greedy_trace(net, image)
        before = torch.get_rng_state()
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"selector.pt"
            s.save_selector(path, net, seed=17, epoch=1, data_sha256="0"*64)
            drop = s.load_selector(path, "cpu")
            with self.assertRaises(ValueError):
                drop(image[:30])
            class Bank:
                training = False
                window_size = 30
                bank = {0: {"window":[]}}

                def _upd_to_window(self, key, vector):
                    self.bank[key]["window"].append(vector)

            bank = Bank()
            with window_eviction(bank, drop):
                for i in range(len(image)):
                    window = bank.bank[0]["window"]
                    if i in (60, 90):
                        self.assertTrue(torch.equal(torch.cat(window), image[windows[i//30-2]]))
                    if i >= 30:
                        self.assertEqual(drop(torch.cat([*window, image[i:i+1]])), drops[i-30].item())
                    bank._upd_to_window(0, image[i:i+1])
            self.assertEqual(drop(image[:31]), drops[0].item())
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_greedy_tie_is_fifo(self):
        net = s.initialize(17, "cpu")
        with torch.no_grad():
            for param in net.parameters():
                param.zero_()
        demos = [episode(4)]
        windows, drops = s.greedy_trace(net, demos[0]["image"])
        self.assertTrue(torch.equal(windows, torch.arange(30, 90).view(2, 30)))
        self.assertEqual(len(drops), 91)
        report, _ = s.evaluate(net, demos, late_cost)
        self.assertEqual(report["overall"]["evict_oldest"], 91)
        self.assertEqual(report["overall"]["changed_windows"], 0)
        self.assertEqual(report["overall"]["selector_minus_fifo"], 0)

    def test_checkpoint_selection_and_noise_pairing(self):
        seen = []
        def make_cost(demos, replicate):
            self.assertEqual({d["split"] for d in demos}, {"train" if replicate else "dev"})
            def cost(rows, t, kept):
                seen.append(replicate)
                if not replicate:
                    return torch.ones(len(rows))
                return late_cost(rows, t, kept)
            return cost

        splits = {"train":[episode(0), episode(1)], "dev":[episode(4)]}
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            summary = s.fit(splits, make_cost, out, seed=17, device="cpu", epochs=5,
                            paths=2, batch_size=2, data_sha256="1"*64)
            self.assertEqual(seen, [1, 0, 0, 2, 3, 0, 4, 5, 0])
            self.assertEqual(summary["selected_epoch"], 1)
            self.assertEqual(s.digest(out/"selector.pt"), s.digest(out/"epoch_1.pt"))
            self.assertEqual([d["epoch"] for d in summary["checkpoints"]], [1, 3, 5])
            for e in (1, 3, 5):
                report = json.loads((out/f"dev_{e}.json").read_text())
                self.assertEqual([d["episode_id"] for d in report["episodes"]], [4])
            fit = json.loads((out/"fit.json").read_text())
            self.assertEqual(fit["dev_queries"], 8)
            self.assertEqual(sum(r["sampled_writes"] for r in fit["train"]), 5*2*60*2)
            self.assertGreater(fit["train"][0]["grad_norm_mean"], 0)


if __name__ == "__main__":
    unittest.main()
