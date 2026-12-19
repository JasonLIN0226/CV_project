import torch

from scripts.train_scorer import acquisition_motion as acq
from scripts.train_scorer import acquisition_motion_c as study
from scripts.evaluate import acquisition_motion as ev
from scripts.evaluate import acquisition_motion_c as evc


@torch.no_grad()
def test_matched_reader_replay():
    torch.manual_seed(709)
    q = torch.tensor([8, 8, 9, 9, 10, 10, 10, 10])
    batch = dict(x=torch.randn(len(q), 11, 128), y=torch.randn(len(q), 17, 128),
                 q=q, act=torch.randn(len(q), 16, 2), raw=torch.randn(len(q), 17, 256),
                 xy=torch.randn(len(q), 17, 2), good=torch.zeros(len(q), 17, dtype=torch.bool),
                 diagnostic=torch.tensor([[2, 3]]).repeat(len(q), 1))
    batch["good"][:, 2:4] = True
    prep = dict(ys=torch.tensor(.7), ym=torch.randn(256), basis=torch.randn(256, 128)/16.,
                w=torch.randn(256, 2).double()/16, b=torch.randn(2).double())
    base, empty, shared = acq.Recent(), acq.Residual(), acq.Residual()
    torch.nn.init.normal_(shared.out[-1].weight, std=.15)
    actors = {s: acq.Selector() for s in acq.SEEDS}
    nets = base, empty, shared, actors
    out, diag = ev.score_all(batch, prep, nets)
    assert diag["mismatched_swaps"]["A4_17"] == 0
    slots = study.retained(batch, actors[17])
    labels = evc.score_targets(batch, prep)
    rr, clocks = torch.where((torch.arange(10)[None] >= 5) & (torch.arange(10)[None] < q[:, None]))
    early = rr, clocks, clocks == 6, torch.full((len(rr), 2), -1)
    values, _ = evc.score_model(batch, labels, base, shared, slots, slots, early)
    for name, match in [("fixed", "A4_17"), ("native", "A4_17"), ("fifo", "A3_FIFO"),
                        ("random", "A2_random"), ("informative", "diagnostic_cue"), ("mask", "masked")]:
        ref = torch.as_tensor(out[match][:, :4]).view(len(q), 2, 2).mean(-1)
        actual = torch.as_tensor(values[name]).float()
        torch.testing.assert_close(ref, actual, atol=1e-5, rtol=1e-5)
    short = ev.short_range(batch, prep, nets, [(i, 6) for i in range(len(q))])
    torch.testing.assert_close(torch.as_tensor(short["A4_17"]),
                               torch.as_tensor(values["fixed_short"][:, 0]).float(), atol=1e-5, rtol=1e-5)
