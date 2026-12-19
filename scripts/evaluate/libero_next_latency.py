"""Single-trajectory CPU decision timing with resident templates and recorded positions."""
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from scripts.evaluate import libero_next_short_score as short

base, source, sha, OUT = short.base, short.src, short.sha, short.OUT
N = base.N


def main():
    rows = [r for s in (*source.FIT,*source.VAL) for r in short.read(s)[0]]
    recent, hist, _ = base.inputs(rows)
    labels = short.check.reconstruct(rows,'success')[:N]
    bank = hist[:N].astype(np.int32)
    recent_bank = recent[:N].astype(np.int32)
    lookup = json.loads((OUT/'bit.json').read_text())['short']['decision']
    cutoff = lookup['threshold_mm']
    policy = np.asarray(lookup['policy'])
    record = json.loads((OUT/'short_results.json').read_text())['results']['success']
    expected = {**record['act'], 'bit':lookup['decisions']}
    def read_now(now):
        return np.square(now-recent_bank).sum((1,2))
    def bit(x, now):
        side = int(x[-1,1]>cutoff)
        return policy[side]
    def recent_only(x, now):
        return base.old.commands(read_now(now),labels)
    def full(x, now):
        d = np.square(x-bank).sum((1,2))
        return base.old.commands(read_now(now)+d,labels)
    def fifo(x, now):
        d = np.square(x[-2:]-bank[:,-2:]).sum((1,2))
        return base.old.commands(read_now(now)+d,labels)
    def causal(x, now):
        slots = [(0,x[0]),(1,x[1])]
        def distances(records):
            return np.array([np.square(v-bank[:,t]).sum(-1) for t,v in records])
        for t in range(2,60):
            slots.append((t,x[t]))
            costs = distances(slots)
            total = costs.sum(0)
            a = base.old.commands(total-costs,labels)
            support = base.old.votes(total,labels)
            ix = int(support[np.arange(3),a].sum(-1).argmax())
            slots.pop(ix)
        return base.old.commands(read_now(now)+distances(slots).sum(0),labels)
    def displacements(x, now):
        state = np.empty((3,2),dtype=np.int16)
        for k in range(3):
            state[k] = x[20*k,1::2]
            state[k] = x[20*k+19,1::2]-state[k]
        return base.old.commands(read_now(now)+np.square(state-compact).sum((1,2)), labels)
    compact = base.summarize(hist[:N]).astype(np.int32)
    timing = {}
    for name, fn in dict(recent=recent_only,history=full,fifo=fifo,bit=bit,causal=causal,displacement=displacements).items():
        for k in range(3):
            fn(hist[N+k],recent[N+k])
        elapsed = []
        for i in range(N,len(rows)):
            x, now = hist[i],recent[i]
            start = perf_counter_ns()
            decision = fn(x,now)
            elapsed.append((perf_counter_ns()-start)/1000.)
            np.testing.assert_array_equal(decision,expected[name][i-N])
        timing[name] = dict(median_us=float(np.median(elapsed)),p90_us=float(np.percentile(elapsed,90)),
                            samples=len(elapsed),raw_us=elapsed)
    report = dict(source=sha(Path(__file__)),study=sha(OUT/'short_results.json'),bit=sha(OUT/'bit.json'),
                  timings=timing)
    with (OUT/'latency.json').open('x') as dest:
        dest.write(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print({k:(round(v['median_us'],2),round(v['p90_us'],2)) for k,v in timing.items()})


if __name__=='__main__':
    main()
