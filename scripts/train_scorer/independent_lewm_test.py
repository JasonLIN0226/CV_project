"""Native policy checks including exhaustive histories, gradients and causality."""
import torch

from scripts.evaluate import independent_lewm_native as evaluate
from scripts.train_scorer import independent_lewm as le
from scripts.train_scorer import acquisition_motion as dp


def walk(actor, x, q, cost, a=2, pair=(0, 1)):
    if a+3 > q:
        return cost[pair]
    pool = torch.tensor([*pair, a]).reshape(1, 3)
    probs = actor.score(x[:, pool[0]], x[:, a+1:a+4].mean(1), pool)[0].softmax(0)
    after = [(pair[1], a), (pair[0], a), pair]
    return sum(p*walk(actor, x, q, cost, a+1, m) for p, m in zip(probs, after))


def main():
    torch.manual_seed(107)
    x = torch.randn(4, 10, le.D)
    q = torch.tensor([6, 7, 8, 9])
    n = x.shape[1]-3
    actor = le.Actor()
    graph = dp.graph_for(n, "cpu")
    costs = torch.rand(len(x), n, n)
    small = torch.stack([walk(actor, x[i:i+1], q[i], costs[i]) for i in range(2)])
    full = dp.risk(actor(x, graph), graph, q+1, costs)
    torch.testing.assert_close(small, full[:2])
    for a, b in zip(torch.autograd.grad(small.sum(), tuple(actor.parameters())),
                    torch.autograd.grad(full[:2].sum(), tuple(actor.parameters()))):
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-4)
    print("exact enumeration and gradients passed")
    slots = le.deploy(x, q, actor)
    assert (slots[:, 0] < slots[:, 1]).all() and (slots[:, 1] < q-2).all()
    hard = dp.risk(actor(x, graph), graph, q+1, costs, hard=True)
    torch.testing.assert_close(hard, costs[torch.arange(4), slots[:, 0], slots[:, 1]])
    alter = x.clone()
    alter[torch.arange(10)[None] > q[:, None]] += 100.
    assert torch.equal(slots, le.deploy(alter, q, actor))
    for i, stop in enumerate(q):
        assert torch.equal(slots[i:i+1], le.deploy(x[i:i+1, :stop+1], q[i:i+1], actor))
    print("greedy rollout and future masking passed")
    batch = dict(x=x, q=q, pred=torch.rand(4, 2, le.D), target=torch.rand(4, 2, le.D), act=torch.rand(4, 2, 3, 10))
    model, empty, logs = le.fit_reader(batch, 17, epochs=2)
    assert logs["updates_each"] == 2
    t = torch.arange(4)
    clock, context, pred, label = le.read(batch, t, 0)
    v, ok = le.memory(x, t, clock, torch.full((4, 2), -1))
    assert v.count_nonzero() == 0 and not ok.any()
    torch.testing.assert_close(empty(context, (v, ok)), empty(context, (v+10, ok)))
    matrix, count = le.table(batch, model, slot=0)
    assert count == int(((clock-2)*(clock-3)//2).sum())
    slot = le.deploy(x, clock, actor)
    yh = pred+model(context, le.memory(x, t, clock, slot))
    torch.testing.assert_close((yh-label).square().mean(-1), matrix[t, slot[:, 0], slot[:, 1]])
    _, log = le.fit_actor(x, clock, matrix, 29, epochs=2)
    assert log["updates"] == 2
    print("matched fit and masked metadata passed")
    dummy = {k: v.repeat(24, *([1]*(v.ndim-1))) for k, v in batch.items()}
    with torch.inference_mode():
        for clock in (0, 1):
            values, components, slots, count = evaluate.evaluate(dummy, model, empty, {17: actor}, clock)
            assert values[17]["A4"].shape == (96,) and count > 0
            assert components[17]["A4"].shape == (32, 2) and slots[17].shape == (96, 2)
    print("native development scoring dry run passed")


if __name__ == "__main__":
    main()
