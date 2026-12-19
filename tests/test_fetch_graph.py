"""Independent checks at the 16-item, 40-path FetchSlide training horizon."""

from itertools import combinations
import unittest

import torch

from scripts.train_scorer import physical_policy as policy


def forward_reference(model, x, costs):
    """Push probability mass forward using tuple keys in lexicographic order."""
    occupancy = {(0, 1): x.new_ones(len(x))}
    ce = []
    for arrival in range(2, 16):
        pairs = list(combinations(range(arrival), 2))
        pools = [(a, b, arrival) for a, b in pairs]
        logits = model(x[:, pools], arrival)
        probabilities = logits.softmax(-1)
        updated = {}
        held = []
        for column, (a, b) in enumerate(pairs):
            successors = [(b, arrival), (a, arrival), (a, b)]
            held.append(torch.stack([costs[:, i, j] for i, j in successors], dim=1))
            for d, pair in enumerate(successors):
                flow = occupancy[a, b] * probabilities[:, column, d]
                updated[pair] = updated.get(pair, 0.) + flow
        occupancy = updated
        target = torch.softmax(-10 * torch.stack(held, dim=1), dim=2)
        ce.append(-(target * logits.log_softmax(-1)).sum(-1))
    torch.testing.assert_close(sum(occupancy.values()), x.new_ones(len(x)))
    risk = sum(mass * costs[:, a, b] for (a, b), mass in occupancy.items())
    return risk, torch.cat(ce, dim=1).mean(1)


def forty_paths(model, x, costs, tape):
    """Enumerate each sampled path explicitly, without graph indices or deduplication."""
    batch = torch.arange(len(x))[:, None]
    kept = [[[0, 1] for _ in range(40)] for _ in range(len(x))]
    path_logp = 0.
    for arrival, draws in enumerate(tape, 2):
        pool = [[pair + [arrival] for pair in row] for row in kept]
        features = x[batch[:, :, None], torch.tensor(pool)]
        probabilities = model(features, arrival).softmax(-1)
        drop = (draws[..., None] >= probabilities.detach().cumsum(-1)).sum(-1)
        path_logp = path_logp + probabilities[batch, torch.arange(40), drop].log()
        for row, decisions in zip(pool, drop.tolist()):
            for triple, index in zip(row, decisions):
                triple.pop(index)
        kept = pool
    i, j = torch.tensor(kept).unbind(-1)
    terminal = costs[batch, i, j]
    baseline = torch.stack([torch.cat((terminal[:, :k], terminal[:, k+1:]), 1).mean(1)
                            for k in range(40)], 1)
    return terminal.mean(1), (path_logp * (terminal - baseline)).mean(1)


class TestFetchGraph(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        self.rng = torch.Generator().manual_seed(280)
        x = torch.randn(3, 16, 4, generator=self.rng, dtype=torch.double)
        x[:, :, 0] = torch.arange(16) / 15
        c = torch.randint(2, (3, 16, 16), generator=self.rng).double()
        c[:, torch.ones(16, 16, dtype=torch.bool).tril()] = float("nan")
        self.x, self.c = x, c
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(17)
            self.model = policy.Policy(4, width=8).double()

    def compare_gradient(self, a, b):
        params = tuple(self.model.parameters())
        left = torch.autograd.grad(a.mean(), params)
        right = torch.autograd.grad(b.mean(), params, retain_graph=True)
        for u, v in zip(left, right):
            torch.testing.assert_close(u, v, rtol=1e-10, atol=1e-12)

    def test_terminal_and_held_survivor_values_with_forward_mass(self):
        ref, ce_ref = forward_reference(self.model, self.x, self.c)
        exact = policy.exact_cost(self.model, self.x, self.c)
        ce = policy.ce_loss(self.model, self.x, self.c, beta=.1)
        torch.testing.assert_close(exact, ref, rtol=0., atol=1e-12)
        torch.testing.assert_close(ce, ce_ref, rtol=0., atol=1e-12)
        self.compare_gradient(exact, ref)
        self.compare_gradient(ce, ce_ref)

    def test_exact_directional_derivative(self):
        weights = tuple(self.model.parameters())
        direction = [torch.randn(w.shape, dtype=w.dtype, generator=self.rng) for w in weights]
        risk = policy.exact_cost(self.model, self.x, self.c).mean()
        deriv = sum((g * d).sum() for g, d in zip(torch.autograd.grad(risk, weights), direction))
        delta = 1.e-5
        with torch.no_grad():
            values = []
            original = [w.clone() for w in weights]
            for sign in (1, -1):
                for w, base, d in zip(weights, original, direction):
                    w.copy_(base + sign * delta * d)
                values.append(policy.exact_cost(self.model, self.x, self.c).mean())
        torch.testing.assert_close(deriv, (values[0] - values[1]) / (2 * delta), rtol=2.e-7, atol=1.e-9)

    def test_sampled_paths_and_leave_one_out_score(self):
        tape = torch.rand(14, 3, 40, dtype=torch.double, generator=self.rng)
        risk, score = forty_paths(self.model, self.x, self.c, tape)
        estimate = policy.sampled_loss(self.model, self.x, self.c, paths=40, tape=tape)
        torch.testing.assert_close(estimate, risk, atol=1.e-12, rtol=0.)
        self.compare_gradient(estimate, score)

    def test_same_selector_work_on_miniature_fit(self):
        runs = policy.compare(self.x, self.c, imitation_cost=1 - self.c,
                              batch_size=2, width=8, pretrain_epochs=1, epochs=1)
        self.assertEqual(runs["sampled"].stats["sampled_paths"], 3 * 40)
        for mode in ("sampled", "ce", "exact", "imitation"):
            stats = runs[mode].stats
            self.assertEqual(stats["scored_pools"], 3 * 560)
            self.assertEqual(stats["linear_macs"], runs["ce"].stats["linear_macs"])
            self.assertEqual(stats["order_sha256"], runs["ce"].stats["order_sha256"])
            self.assertEqual(stats["initial_sha256"], runs["b0"].stats["final_sha256"])
