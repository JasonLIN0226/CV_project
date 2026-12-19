import torch

from scripts.train_scorer import acquisition_motion as base
from scripts.train_scorer import acquisition_motion_extensions as ext


def episode(seed):
    gen = torch.Generator().manual_seed(seed)
    return dict(x=torch.randn(3, 10, 128, generator=gen),
                act=torch.randn(3, 15, 2, generator=gen),
                y=torch.randn(3, 16, 128, generator=gen), q=torch.tensor([6, 8, 9]))


def test_attention_empty_and_ignored():
    data = episode(81)
    recent = base.Recent()
    attn = ext.Attention(recent)
    rows = torch.arange(3)
    ctx = base.context(data, rows, data["q"])
    mem = torch.randn(3, 5, 131)
    valid = torch.zeros(3, 5, dtype=torch.bool)
    assert torch.equal(attn(ctx, (mem, valid)), torch.zeros(3, 2, 128))
    torch.nn.init.normal_(attn.out[-1].weight)
    p = attn(ctx, (mem, valid))
    torch.testing.assert_close(p, attn(ctx, (mem*3, valid)))
    assert not any(param.requires_grad for param in attn.frozen.parameters())
    assert torch.isfinite(p).all()


def test_gradients_obey_split_boundaries():
    r, s = episode(71), episode(72)
    world, adapter, actor = base.Recent(), base.Residual(), base.Selector()
    torch.nn.init.normal_(adapter.out[-1].weight, std=.1)
    graphs = [base.graph_for(6, "cpu") for _ in range(2)]
    cost, _ = ext.differentiable_table(r, world, adapter)
    direct_cost, _ = base.table(r, world, adapter)
    torch.testing.assert_close(cost, direct_cost)
    ls, lr, _, _ = ext.split_loss(r, s, world, adapter, actor, graphs)
    ls.backward()
    assert all(p.grad is None for p in list(world.parameters())+list(adapter.parameters()))
    assert sum(float(p.grad.abs().sum()) for p in actor.parameters()) > 0
    actor.zero_grad(set_to_none=True)
    lr.backward()
    assert all(p.grad is None for p in actor.parameters())
    for model in (world, adapter):
        assert sum(float(p.grad.abs().sum()) for p in model.parameters()) > 0


def test_extra_updates(monkeypatch, tmp_path):
    monkeypatch.setattr(ext, "STEPS", 2)
    monkeypatch.setattr(base, "BATCH", 3)
    r, s = episode(71), episode(72)
    world, adapter, actor = base.Recent(), base.Residual(), base.Selector()
    torch.nn.init.normal_(adapter.out[-1].weight, std=.1)
    before = {k: base.digest(v) for k, v in {"base": world, "adapter": adapter, "actor": actor}.items()}
    for arm in ext.ARMS:
        out = ext.joint(r, s, world, adapter, actor, arm, 17, 43, tmp_path)
        assert (out["weights"]["base"] != before["base"]) == (arm == "A7")
        assert (out["weights"]["adapter"] != before["adapter"]) == (arm != "extra_selector")
        assert out["weights"]["actor"] != before["actor"]
