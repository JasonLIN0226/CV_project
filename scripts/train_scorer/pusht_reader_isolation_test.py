"""Preflight of matched draws, train-row extraction, and the two reader regimes."""
import io
import sys
from zipfile import ZipFile

import numpy as np
import torch

from scripts.train_scorer import pusht_reader_isolation as R


def checks():
    n = R.BS
    q = torch.arange(n)%5 + 15
    cue = torch.tensor([2, 4]).expand(n, -1)
    modes = R.plan(q, 17, epochs=2)
    replay = R.plan(q, 17, epochs=2)
    for x,y in zip(modes, replay):
        assert torch.equal(x,y)
    order, draws, pairs = modes
    before, mask = R.exposure(draws, pairs, cue, False)
    after, mask2 = R.exposure(draws, pairs, cue, True)
    assert torch.equal(mask, mask2) and torch.equal(before[draws!=3], after[draws!=3])
    assert (after[draws==3] == torch.tensor([2,4])).all()
    for i in range(len(draws)):
        assert torch.equal(draws[i,order[i]].bincount(), torch.full((4,), 16))
    sample = np.arange(8*7*6, dtype=np.float32).reshape(8,7,6)
    stream = io.BytesIO()
    np.savez(stream, data=sample)
    indices = np.array([0,2,3,6])
    with ZipFile(stream) as z:
        selected = R.rows_from_archive(z,"data",indices,len(sample))
        np.testing.assert_array_equal(selected,sample[indices])
    try:
        R.guard("open", ("validation.pt",))
    except PermissionError:
        pass
    else:
        raise ValueError("Development guard is disabled")
    print("Synthetic schedule, archive selection and guard checks passed")


def main(args):
    checks()
    sys.addaudithook(R.guard)
    reports = {}
    for seed in R.SEEDS:
        data, bases, marker, cue, ids, groups, receipt = R.load(args,seed,"train")
        schedule, exposure = R.schedules(data["ordinary"]["q"],seed,marker,cue)
        assert exposure["cue"]["intervention_hit"] == 1.
        assert exposure["random"]["intervention"] == 2880*60//4
        assert exposure["cue"]["pairs"] == exposure["random"]["pairs"] == 2880*60//2
        reports[seed] = dict(inputs=receipt, exposure=exposure)
        if seed != R.SEEDS[0]:
            continue
        rows = torch.arange(R.BS)
        for p in R.AXES[0]:
            d = {k:v[rows] for k,v in data[p].items()}
            ctx, bank = R.bank(d)
            order, mode, pair = R.plan(d["q"],seed,epochs=2)
            selected, valid = R.exposure(mode,pair,cue[rows],True)
            mem = bank[rows[:,None], selected[0]].masked_fill(~valid[0,:,:,None],0.)
            direct = R.A.slots(d,rows,d["q"],selected[0],valid[0])
            torch.testing.assert_close(mem,direct,rtol=0,atol=0)
            assert not mem[~valid[0]].any()
            base = R.A.Reader().eval().requires_grad_(False)(ctx)
            for regime in R.AXES[2]:
                model, log = R.fit_reader(d,bases[p],(ctx,bank),seed,regime,(order,selected,valid),
                                          base if regime=="residual" else None,epochs=2)
                assert log["updates"] == 2
                pred = R.forward(model,ctx,mem,valid[0],base)
                assert tuple(pred.shape)==(64,2,128) and torch.isfinite(pred).all()
            print("Verified differentiable readouts", args.version, p)
    print("Alignment checks passed", args.version, list(reports))


if __name__=="__main__":
    main(R.parse())
