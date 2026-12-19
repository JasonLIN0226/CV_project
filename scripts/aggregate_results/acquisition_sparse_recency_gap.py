"""Account for the gap between a diagnostic one-slot intervention and causal selection."""
from pathlib import Path
import json
import numpy as np

from scripts.aggregate_results.acquisition_sparse_slots import G, conditional, fmt


def main():
    paths=['slots_paired.json','recency_paired.json','baselines_paired.json']
    slots,recency,original=(G.read(G.OUT/k) for k in paths)
    assert slots['source']==G.sha(G.OUT/paths[-1])
    result=dict(script=G.sha(Path(__file__)),sources={p:G.sha(G.OUT/p) for p in paths},comparisons={})
    lines=['# Why did the one-slot exchange help more than reserving a recent slot?',
        '','The [exchange](slots_paired.md) averages over which of two marked frames to retain. The [causal policies](recency_paired.md) have to choose. This post hoc analysis aligns the two interventions exactly on v5c with 192 new distractor steps.','',
        '| PaFu-KV policy | Cases | Causal minus original | Random choice minus original | Causal minus random choice [95%] |',
        '|---|---:|---:|---:|---:|']
    q=np.array(G.read(G.OUT/'changes_replay.json')['versions']['v5c']['delays']['192']['query'])
    for old,new in [('pafu_write','write_latest'),('pafu_rescore','rescore_latest')]:
        original_rows=[r['dynamic192'][old] for r in original['data']['v5c']['raw']]
        a=np.array([row['kept'] for row in original_rows])
        changed=recency['cases']['dynamic192']['raw']
        b=np.array([row[new]['kept'] for row in changed])
        double=np.array([row[old]['count'] for row in slots['raw']])==2
        assert (b[:,:,1]==q[None,:]-4).all()
        assert ((b[:,:,:1]==a).sum(-1)[double]==1).all()
        original_loss=np.array([row['loss'] for row in original_rows])
        online=np.array([row[new]['horizon'] for row in changed]).mean(-1)
        randomized=np.array([row[old]['latest'] for row in slots['raw']])
        choice=conditional(online-randomized,double)
        factual=conditional(online-original_loss,double)
        swap=conditional(randomized-original_loss,double)
        outside=G.paired((online-original_loss)*(~double))
        combined=G.paired(online-original_loss)
        assert abs(choice['mean']+swap['mean']-factual['mean'])<1e-9
        assert abs(factual['mean']*double.mean()+outside['mean']-combined['mean'])<1e-9
        result['comparisons'][old]=dict(conditional_causal=factual,conditional_random=swap,
            choice=choice,other_contribution=outside,overall=combined)
        lines.append(f"| {old[5:].replace('_',' ')} | {double.sum()} | {factual['mean']:+.5f} | {swap['mean']:+.5f} | {fmt(choice)} |")
    lines+=['','Each case is one sibling and fit where the original PaFu-KV selector kept two marked frames. For every such case, causal reservation kept exactly one of the same two frames and the latest eligible input. The two alternatives therefore differ only in which of the two marked frames remains. The random-choice error is the average from keeping either one, with the latest frame always present. Positive deltas indicate higher error.','',
        'These conditional gaps use the paired 32-family bootstrap. All fits are held fixed. The conditioning uses marker timing and the original policy’s final slots. It is unavailable as an online rule. The remaining histories contribute to the all-episode comparison separately and need not have the same effect.','']
    G.save(G.OUT/'recency_gap.json',json.dumps(result,allow_nan=False))
    text='\n'.join(lines)
    G.save(G.OUT/'recency_gap.md',text)
    print(text)


if __name__=='__main__':
    main()
