"""Fit sampled selectors with no dense cost table at training or evaluation."""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

from scripts.train_scorer import acquisition_sparse as Z
from scripts.train_scorer import acquisition_pusht_crossover as X

A, F, T = X.A, X.F, X.T
ROOT = Path(__file__).resolve().parents[2]
CROSS = 'acquisition_crossover_20261212'
ARMS = ('mixed16','cold16','mixed4')


def guards():
    fitting = [True]
    def check(event,args):
        if fitting[0]:
            T.C.guard(event,args)
        else:
            A.block_private(event,args)
        if event == 'open' and isinstance(args[0], (str,bytes,os.PathLike)):
            p = Path(os.fsdecode(args[0]))
            if p.suffix in ('.py','.pyc'):
                return
            if p.name in ('terminal.pt','mixed_states.pt','terminal_states.pt') or 'teacher_frames' in p.name:
                raise PermissionError(p)
            if fitting[0] and ('validation' in p.name or p.name.startswith(('crossover_','sampled_'))):
                raise PermissionError(p)
    sys.addaudithook(check)
    return fitting


def package(work,v,seed,device):
    root = work / T.SOURCE / v
    path = root / f'reader_{seed}'
    meta = json.loads((path/'fit.json').read_text())
    assert meta['source_sha256']==A.sha(Path(A.__file__)) and meta['seed']==seed
    assert meta['inputs']==A.sha(root/'train.pt') and meta['bases']==A.sha(root/'bases.pt')
    assert meta['checkpoint_sha256']['reader.pt']==A.sha(path/'reader.pt')
    weights = A.load(path/'reader.pt',device)
    base,adapter = A.Reader(),A.Reader(True)
    base.load_state_dict(weights['recent'])
    adapter.load_state_dict(weights['full'])
    for m in base,adapter:
        m.to(device).eval().requires_grad_(False)
    return root,base,adapter,meta


def batch(work,v,split,root,base,adapter,device):
    d = (A.read_train if split=='train' else A.load)(root/f'{split}.pt',device)
    cross = SimpleNamespace(work=work,out=ROOT/'runs'/CROSS)
    y,meta = X.targets(cross,v,split,d,device)
    b = A.load(root/'bases.pt',device)
    return Z.SparseBatch({k:d[k] for k in Z.INPUTS},y,b,base,adapter,deduplicate=True),meta


def fit(net, stream, seed, paths, epochs):
    device = stream.device
    n = len(stream.stops)
    assert n == 2880 and n%A.BATCH==0
    order = torch.stack([torch.randperm(n,generator=torch.Generator().manual_seed(seed+1000*e))
                         for e in range(epochs)])
    rng = torch.Generator(device=device).manual_seed(seed+51000)
    net.train().requires_grad_(True)
    opt = torch.optim.AdamW(net.parameters(),lr=A.DP.LR,weight_decay=A.DP.DECAY)
    tape = torch.empty((stream.steps,A.BATCH,paths),device=device)
    if device.type=='cuda':
        torch.cuda.reset_peak_memory_stats()
    start = A.timer(device)
    curve,account = [],[]
    for epoch, indices in enumerate(order):
        total = torch.zeros((),device=device)
        for rows in indices.split(A.BATCH):
            opt.zero_grad(set_to_none=True)
            tape.uniform_(generator=rng)
            loss = stream.loss(net,rows,tape).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            total.add_(loss.detach())
        curve.append(float(total)*A.BATCH/n)
        if not math.isfinite(curve[-1]):
            raise ValueError("Nonfinite training error")
        account.append(stream.counts.copy())
        print('epoch',epoch+1,'MSE',curve[-1],'s',A.timer(device)-start,'forecasts',stream.counts['reader_calls'],flush=True)
    seconds = A.timer(device)-start
    peak = torch.cuda.max_memory_allocated() if device.type=='cuda' else None
    net.eval().requires_grad_(False)
    counts = stream.counts
    clocks = int((stream.stops-F.FIRST+1).sum())
    assert counts['active_decisions']==counts['sampled_queries']==clocks*epochs*paths
    assert counts['paths']==n*epochs*paths and counts['updates']==n//A.BATCH*epochs
    assert counts['base_calls']==clocks*epochs and counts['base_calls']<=counts['reader_calls']<=counts['sampled_queries']
    assert all(torch.isfinite(p).all() for p in net.parameters())
    return dict(seconds=seconds, peak_bytes=peak, sampled_paths=paths, curve=curve,
                order=X.digest(order), counts=counts, cumulative=account, queries_per_pass=clocks,
                dense_pairs_once=sum(math.comb(int(q)-A.R+2,3)-1 for q in stream.stops))


@torch.no_grad()
def evaluate(net, stream):
    start = A.timer(stream.device)
    rows = torch.arange(len(stream.stops))
    loss,mem,counts = stream.greedy(net,rows)
    q = stream.stops
    lengths = q-F.FIRST+1
    assert len(q)==96 and counts['reader_calls']==counts['base_calls']==int(lengths.sum())
    assert lengths.min()>1 and torch.isfinite(loss).all()
    loss,mem = loss.cpu(),mem.cpu()
    active = torch.arange(stream.steps)[None] < lengths[:,None]
    assert (loss[~active]==0).all() and (mem[~active]==-1).all()
    kept = mem[rows,lengths-1]
    actual = A.streaming(stream.d,rows.to(stream.device),net).cpu()
    torch.testing.assert_close(kept,actual)
    end = loss[rows,lengths-1].mean(-1)
    early = (loss.mean(-1).sum(1)-end)/(lengths-1)
    return dict(terminal=end.tolist(),early=early.tolist(),mixed=(.5*(early+end)).tolist(),
                kept=kept.tolist(),age=(q[:,None]-kept).tolist(),retained=mem.tolist(),
                mse=loss.tolist(),q=q.tolist(),counts=counts,seconds=A.timer(stream.device)-start)


def run(args):
    fitting = guards()
    v,seed = X.W.TASKS[args.task%6]
    arm = ARMS[args.task//6]
    paths = 4 if arm=='mixed4' else 16
    actor = A.SEEDS[seed]
    device = torch.device('cuda')
    cfg = args.work / CROSS / v / f'reader_{seed}'
    folder = args.work / args.out.name / v / f'reader_{seed}' / arm
    dest = args.out / v / f'{arm}_{seed}.json'
    dest.parent.mkdir(parents=True,exist_ok=True)
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/'fit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if dest.exists():
            raise FileExistsError(dest)
        ref = json.loads((cfg/'fit.json').read_text())
        old = ref['signature']
        assert old['gpu']==torch.cuda.get_device_name() and 'H200' in old['gpu']
        assert old['torch']==str(torch.__version__) and old['selector']==actor
        assert old['variant']==v and old['seed']==seed
        for module in (X,X.W,T,A,X.B,F,F.R):
            p = Path(module.__file__)
            assert old['code'][p.name]==A.sha(p)
        root,base,adapter,meta = package(args.work,v,seed,device)
        assert meta['checkpoint_sha256']==old['origin']
        frozen = [p.clone() for m in (base,adapter) for p in m.parameters()]
        stream,labels = batch(args.work,v,'train',root,base,adapter,device)
        assert labels==old['train']
        torch.manual_seed(actor)
        net = F.R.Scorer().to(device)
        if arm.startswith('mixed'):
            init = cfg/'mixed_B0.pt'
            initial = A.sha(init)
            assert initial==ref['arms']['mixed_B0']['sha256']==ref['arms']['mixed_mixed_DP']['initial_sha256']
            net.load_state_dict(A.load(init,device))
        else:
            initial = X.digest(torch.cat([p.detach().flatten() for p in net.parameters()]))
        code = [Path(m.__file__) for m in (Z,A,A.DP,X,X.B,T,X.P,F,F.R,X.W)]
        code.extend([Path(__file__),args.out/'protocol.md'])
        stamp = dict(seed=seed,actor=actor,version=v,arm=arm,initial=initial,world=old['origin']['reader.pt'],
                     source={str(p.resolve().relative_to(ROOT)):A.sha(p) for p in code},
                     gpu=old['gpu'],torch=old['torch'],train=labels,basis=meta['bases'])
        checkpoint = folder/'final.pt'
        if not (folder/'fit.json').is_file():
            info = fit(net,stream,actor,paths,A.DP.EPOCHS)
            assert all(torch.equal(p,w) and not p.requires_grad for p,w in zip(
                [p for m in (base,adapter) for p in m.parameters()],frozen))
            F.atomic_save(net.state_dict(),checkpoint)
            trained = dict(signature=stamp,train=info,checkpoint=A.sha(checkpoint),job=os.environ['SLURM_JOB_ID'])
            X.write_json(folder/'fit.json',trained)
        trained = json.loads((folder/'fit.json').read_text())
        assert trained['signature']==stamp and trained['checkpoint']==A.sha(checkpoint)
        del stream
        net.load_state_dict(A.load(checkpoint,device))
        net.eval().requires_grad_(False)
        fitting[0]=False
        vstream,receipt = batch(args.work,v,'validation',root,base,adapter,device)
        groups = json.loads((root/'groups.json').read_text())
        assert len(groups)==96 and len(set(groups))==32
        result = evaluate(net,vstream)
        X.write_json(dest,dict(fit=trained,families=groups,development=receipt,scores=result))
        print('Complete',dest,sum(result['mixed'])/96)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--work',required=True,type=Path)
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--task',required=True,type=int,choices=range(18))
    run(parser.parse_args())
