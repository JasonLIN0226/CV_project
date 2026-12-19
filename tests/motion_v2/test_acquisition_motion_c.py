import torch

from scripts.train_scorer import acquisition_motion as acq
from scripts.train_scorer import acquisition_motion_c as study


def sample():
    torch.manual_seed(29)
    return dict(x=torch.randn(5, 12, 128), y=torch.randn(5, 18, 128),
                q=torch.tensor([6, 9, 10, 11, 8]), act=torch.randn(5, 17, 2))


def test_policy_histories():
    data = sample()
    rows = torch.arange(len(data["q"]))
    actor = acq.Selector()
    for rule in ("visual", "learned"):
        path = study.retained(data, actor, rule)
        terminal = path[rows, data["q"]]
        torch.testing.assert_close(terminal, acq.online(actor, data, rule))
        for clock in range(5, data["x"].shape[1]):
            mem = path[:, clock]
            assert (mem[:, 0] >= 0).all() and (mem[:, 1] <= clock-4).all()
            assert (mem[:, 0] < mem[:, 1]).all()
            if clock > 5:
                old = path[:, clock-1]
                assert ((mem == (clock-4)) | (mem[:, :, None] == old[:, None, :]).any(-1)).all()


def test_round_budgets_and_immutable_controls(monkeypatch, tmp_path):
    data = sample()
    monkeypatch.setattr(study, "ROUNDS", 2)
    monkeypatch.setattr(study, "ADAPTER_EPOCHS", 1)
    monkeypatch.setattr(study, "SELECTOR_EPOCHS", 1)
    base, initial = acq.freeze(acq.Recent()), acq.freeze(acq.Residual())
    actor = acq.freeze(acq.Selector())
    cost, _ = acq.table(data, base, initial)
    report = study.run_cell(data, data, base, initial, actor, cost, tmp_path, 17, 29)
    by = {(r["arm"], r["round"]): r for r in report["rounds"]}
    for r in (1, 2):
        for arm in ("C0", "C1", "C2"):
            assert by[arm, r]["selector_updates"] == 1
        assert by["C0", r]["adapter_updates"] == 0
        assert by["C2_reader", r]["selector_updates"] == 0
        for arm in ("C1", "C2", "C2_reader"):
            assert by[arm, r]["adapter_calls"] == 10
            assert by[arm, r]["reader_order"] == by["C1", r]["reader_order"]
    assert by["C2", 1]["adapter_sha256"] == by["C2_reader", 1]["adapter_sha256"]
    assert acq.digest(actor) == report["selector"]
    assert acq.digest(initial) == report["adapter"]
