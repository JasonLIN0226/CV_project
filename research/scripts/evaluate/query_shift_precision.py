"""Reproduce the original warm start on the original final-query cost tensor."""
import json
import math
import os
import sys
import torch
from scripts.train_scorer import query_shift_common as Q

A, X = Q.A, Q.X


def held(table, end):
    # For terminal feedback only, a pair held through q never changes column.
    return {t:table[:,:math.comb(t-A.R+1,2)] for t in range(A.F.FIRST,end+1)}


def run(args):
    sys.addaudithook(A.block_private)
    if args.condition != 'final' or 'H200' not in torch.cuda.get_device_name():
        raise ValueError('This numerical replay requires the H200 final-only protocol')
    version, seed = Q.TASKS[args.task]
    folder, out = Q.paths(args)
    d,y,b,base,adapter,actor,_ = Q.load(args,'train',torch.device('cuda'))
    origin = Q.read(Q.archive_root(args)/X.W.TRANSFER/version/f'transfer_{seed}.json')['fit']
    reference = Q.read(Q.archive_root(args)/Q.CLOCKS/version/f'crossover_{seed}.json')['fit']['arms']
    original = args.work/(X.W.TRANSFER+'_retry1')/version/f'reader_{seed}'/'terminal.pt'
    if A.sha(original) != origin['checkpoints']['terminal.pt']:
        raise ValueError('Original terminal costs changed')
    old = A.load(original,torch.device('cuda')).mean(-1)
    fresh, _ = A.terminal_table(d,b,base,adapter)
    new = fresh.mean(-1)
    torch.testing.assert_close(new,old,atol=6e-5,rtol=0)
    trained = Q.read(out/'learned_terminal.json')['meta']
    states = A.load(folder/'learned_terminal'/trained['device_folder']/'terminal_states.pt','cuda')
    new_b0 = trained['fit']['arms']['terminal_B0']
    original_b0 = reference['terminal_B0']
    end = int(d['q'].max())
    first = states[:new_b0['sizes'][0]]
    warm = held(old,end)
    current = held(new,end)
    delta = (A.F.targets(warm,first)-A.F.targets(current,first)).abs()
    _, pools, result = X.supervise({k:d[k] for k in ('p','q','actions')},warm,actor)
    if not torch.equal(pools[:len(first)],first):
        raise ValueError('Changed initial pools')
    packed = dict(version=version,seed=seed,job=os.getenv('SLURM_JOB_ID'),
        archive_gpu=origin['gpu'],archive_torch=origin['torch'],
        device=torch.cuda.get_device_name(),torch=str(torch.__version__),
        max_cost_difference=(new-old).abs().max().item(),
        initial_label_max=delta.max().item(),initial_label_mean=delta.mean().item(),
        exact_replay_new_labels=X.digest(A.F.targets(current,states))==new_b0['label_sha256'],
        original_label_hash_restored=result['label_sha256']==original_b0['label_sha256'],
        original_pool_hash_restored=result['pool_sha256']==original_b0['pool_sha256'],
        fresh_cost_same_pools=new_b0['pool_sha256']==original_b0['pool_sha256'])
    print(json.dumps(packed),flush=True)
    Q.write_json(out/'precision.json',packed)


if __name__=='__main__':
    run(Q.parser().parse_args())
