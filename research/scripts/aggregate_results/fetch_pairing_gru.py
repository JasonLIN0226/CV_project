"""Two-byte recurrent controller with a fitted action head and no replay."""
import sys,json
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from scripts.evaluate.physical_fetch_gru import Controller
from scripts.aggregate_results.fetch_pairing import OUT,WORK,paired,sha

def fit(x,y,d,seed,epochs=60):
    torch.manual_seed(seed)
    a,g=y.shape[1:]
    assert a*g%16==0
    model=Controller(a*g//16)
    with torch.no_grad():
        model.head[-1].bias.copy_(torch.logit((y.sum(0)+.5)/(len(y)+1)).flatten())
    opt=torch.optim.AdamW(model.parameters(),lr=.006,weight_decay=.0001)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.0006)
    rng=torch.Generator().manual_seed(seed+1)
    start=perf_counter()
    for _ in range(epochs):
        for j in torch.randperm(len(x),generator=rng).split(128):
            opt.zero_grad(set_to_none=True)
            z=model(x[j]).reshape(len(j),a,g)
            loss=torch.nn.functional.binary_cross_entropy_with_logits(z,y[j])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
        schedule.step()
    elapsed=perf_counter()-start
    model.eval()
    with torch.no_grad():
        start=perf_counter()
        word,scores=model.predict(d)
        assert word.dtype==torch.uint8 and word.numel()==2*len(d)
        scores=scores.reshape(len(d),a,g)
        assert torch.isfinite(scores).all()
        np.testing.assert_allclose(scores.numpy(),model(d).sigmoid().reshape(len(d),a,g).numpy(),atol=2e-6)
        pick=scores.argmax(1).numpy()
    return model,word.numpy(),pick,dict(seed=seed,epochs=epochs,train_seconds=elapsed,
             eval_and_check_seconds=perf_counter()-start,parameters=sum(p.numel() for p in model.parameters()))

def run(tag,seed,n=64):
    torch.set_num_threads(1)
    file=WORK/'rack'/f'{tag}.npz'
    with np.load(file) as f:
        x=torch.from_numpy(f['xt'])
        y=torch.from_numpy(f['yt']).float()
        d=torch.from_numpy(f['x'])
        target=f['y']
    model,word,pick,r=fit(x,y,d,seed)
    v=np.take_along_axis(target,pick[:,None],axis=1).reshape(n,-1).mean(1)
    with (file.parent/f'{tag}_gru{seed}.pt').open('xb') as handle:
        torch.save(model.state_dict(),handle)
    with (file.parent/f'{tag}_gru{seed}.npz').open('xb') as handle:
        np.savez_compressed(handle,word=word,pick=pick)
    r.update(input_sha=sha(file),score=paired(v),fixture_means=v.tolist(),bytes=2)
    with (OUT/f'{tag}_gru{seed}.json').open('x') as handle:
        json.dump(r,handle,indent=2)
    print(tag,seed,r['score'],r['train_seconds'],flush=True)
if __name__=='__main__':
    run(sys.argv[1],int(sys.argv[2]))
