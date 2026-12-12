"""Exhaustive checks of PushT selector credit on short trajectories."""
import math
import unittest

import torch

from bounded_memory.environments.pusht import retention_pusht_cog as R
from scripts.evaluate.pusht_survival import survival
from scripts.train_scorer import pusht_exact_dp as dp


class PushTExactDPTest(unittest.TestCase):
    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(17)
            self.model = R.Scorer(hidden=8).eval()
            self.d = {
                "q": torch.tensor([6, 8, 7, 9, 8]),
                "p": torch.randn(5, 10, 128),
                "actions": torch.randn(5, 22, 2),
            }
            self.rows = torch.tensor([1, 0, 3, 2])
            self.costs = {}
            for t in range(6, 10):
                table = torch.rand(5, math.comb(t - 3, 2))
                table[self.d["q"] < t] += 100
                self.costs[t] = table

    def enumerate_risk(self, row, dense):
        q = self.d["q"][row].item()
        p = self.d["p"][row].numpy()
        actions = self.d["actions"][row].numpy()

        def visit(t, memory):
            pool = memory + [t - 4]
            features = torch.from_numpy(R.state_features(p, actions, t, pool))
            probs = self.model(features[None]).softmax(-1)[0]
            values = []
            for drop in range(3):
                i, j = pool[:drop] + pool[drop + 1:]
                loss = self.costs[t][row, j * (j - 1) // 2 + i]
                if t == q:
                    value = loss * (0.5 if dense and q > 6 else 1.0)
                else:
                    value = visit(t + 1, [i, j])
                    if dense:
                        value = value + 0.5 * loss / (q - 6)
                values.append(value)
            return probs @ torch.stack(values)

        return visit(6, [0, 1])

    def test_value_and_selector_gradient_match_every_deletion_path(self):
        params = tuple(self.model.parameters())
        weights = torch.tensor([0.6, -0.3, 1.2, 0.2])
        for dense in (False, True):
            with self.subTest(dense=dense):
                actual = dp.risk(self.model, self.d, self.costs, self.rows, dense)
                expected = torch.stack([self.enumerate_risk(r, dense) for r in self.rows.tolist()])
                torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)
                grads = torch.autograd.grad(actual @ weights, params)
                reference = torch.autograd.grad(expected @ weights, params)
                for got, want in zip(grads, reference):
                    torch.testing.assert_close(got, want, rtol=2e-4, atol=1e-6)

    def test_each_clock_has_exact_weight_for_each_episode(self):
        q = self.d["q"][self.rows]
        for t in self.costs:
            costs = {k: torch.full_like(v, float(k == t)) for k, v in self.costs.items()}
            for dense in (False, True):
                with self.subTest(clock=t, dense=dense):
                    expected = (q == t).float()
                    if dense:
                        expected[q > 6] *= 0.5
                        expected[q > t] = 0.5 / (q[q > t] - 6).float()
                    actual = dp.risk(self.model, self.d, costs, self.rows, dense)
                    torch.testing.assert_close(actual, expected, atol=2e-7, rtol=1e-6)

    def test_earlier_feedback_is_independent_of_future_inputs(self):
        costs = {t: v if t == 7 else torch.zeros_like(v) for t, v in self.costs.items()}
        changed = {k: v.clone() for k, v in self.d.items()}
        changed["p"][:, 8:] += 100
        changed["actions"][:, 7:] -= 100
        expected = dp.risk(self.model, self.d, costs, self.rows, True)
        actual = dp.risk(self.model, changed, costs, self.rows, True)
        torch.testing.assert_close(actual, expected, atol=2e-7, rtol=1e-6)

    def test_survival_matches_uniform_policy_and_exact_risks(self):
        for p in self.model.parameters():
            p.data.zero_()
        rows = torch.tensor([1, 3])
        marker = torch.zeros(2, 10, dtype=torch.bool)
        marker[0, 2] = marker[1, 3] = True
        initial, choices = survival(self.model, self.d, self.costs, rows, marker)
        initial = torch.tensor(initial)
        choices = torch.tensor(choices)
        torch.testing.assert_close(initial[:, 2], torch.full((2,), (2/3)**3))
        torch.testing.assert_close(choices[:, :2, 2], torch.full((2, 2), (2/3)**2))
        torch.testing.assert_close(choices[:, :2, 5], torch.ones(2, 2))
        torch.testing.assert_close(choices[:, 2, 2], torch.zeros(2))
        for dense in (False, True):
            expected = dp.risk(self.model, self.d, self.costs, rows, dense)
            actual = initial[:, :2].mean(1) if dense else initial[:, 0]
            torch.testing.assert_close(actual, expected)

    def test_one_loss_reaches_every_preceding_decision(self):
        """Actions 5–8 enter only as the last action at clocks 6–9, respectively."""
        row = torch.tensor([3])
        actions = self.d["actions"].requires_grad_()
        for dense, clock in ((False, 9), (True, 9), (True, 8)):
            with self.subTest(dense=dense, clock=clock):
                costs = {t: torch.zeros_like(v) for t, v in self.costs.items()}
                costs[clock][3, 0] = 1.0
                loss = dp.risk(self.model, self.d, costs, row, dense)
                grad, = torch.autograd.grad(loss.sum(), actions)
                magnitude = grad[3].abs().sum(-1)
                self.assertTrue(torch.all(magnitude[5:clock] > 0))
                self.assertEqual(torch.count_nonzero(magnitude[clock:]).item(), 0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA graph replay needs a GPU")
    def test_graph_replay_uses_updated_parameters_and_batches(self):
        d = {k: v.cuda() for k, v in self.d.items()}
        costs = {k: v.cuda() for k, v in self.costs.items()}
        rows = self.rows.cuda()
        for dense in (False, True):
            fast = R.Scorer(hidden=8).cuda()
            slow = R.Scorer(hidden=8).cuda()
            for model in (fast, slow):
                model.load_state_dict(self.model.state_dict())
            optimizer = torch.optim.AdamW(fast.parameters(), lr=dp.LR, weight_decay=dp.DECAY)
            replay = dp.backward_graph(fast, d, costs, rows, dense)
            for batch in (rows, torch.tensor([0, 4, 2, 3], device="cuda"), rows):
                slow.load_state_dict(fast.state_dict())
                slow.zero_grad(set_to_none=True)
                reference = dp.risk(slow, d, costs, batch, dense).mean()
                reference.backward()
                actual = replay(batch)
                torch.testing.assert_close(actual, reference)
                for left, right in zip(fast.parameters(), slow.parameters()):
                    torch.testing.assert_close(left.grad, right.grad, atol=1e-6, rtol=2e-4)
                torch.nn.utils.clip_grad_norm_(fast.parameters(), 1.)
                optimizer.step()


if __name__ == "__main__":
    unittest.main()
