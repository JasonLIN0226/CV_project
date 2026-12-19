"""Independent terminal-value, packing and lineage checks using synthetic readings."""
import json

import numpy as np

from scripts.aggregate_results import fetch_dispatch2_coverage as C
from scripts.aggregate_results import fetch_dispatch2_alternate as D
from scripts.aggregate_results import fetch_dispatch2_interleave as I
from scripts.aggregate_results import fetch_dispatch2_inventory as B
from scripts.aggregate_results import fetch_dispatch2_stress as S

R, W, A, F = I.R, I.W, I.A, I.F


def lineage():
    modules = dict(pilot=A, stress=S, waves=W, register=R, inventory=B, interleave=I, coverage=C, alternate=D)
    for name, module in modules.items():
        result = json.loads((A.OUT/f"{name}.json").read_text())
        assert F.sha(module.__file__) == result["script"]
        assert F.sha(A.OUT/f"{name}.md") == result.get("plan",result.get("protocol"))
        if "prior" in result:
            source = "waves" if name=="register" else "register"
            assert F.sha(A.OUT/f"{source}.json") == result["prior"]
        for branch in ("results","adjacent"):
            for case in result.get(branch,[]):
                if "families" not in case:
                    continue
                for k,v in case["families"].items():
                    v = np.asarray(v)
                    assert len(v)==(24 if name=="inventory" else 48)
                    assert np.isclose(v.mean(), np.atleast_1d(case["summary"][k])[0])
    assert F.sha(F.WORK/"train.npz")==json.loads((F.OUT/"train.json").read_text())["sha256"]


def check_values(rng):
    for module, bins in [(A,16),(B,8)]:
        tags = np.array([(i,j) for i in range(256) for j in range(256) if i//bins!=j//bins])
        table = rng.normal(size=(bins+1,bins+1,1))
        actual = module.terminal(table)[tags[:,0],tags[:,1]]
        expected = module.forecast(tags,table).max(axis=1)[:,0]
        np.testing.assert_allclose(actual, expected)
    c = rng.integers(0,16,(8,2,8))
    order = list(range(8,16))+I.ORDER
    plan = A.backup(A.terminal(rng.uniform(size=(17,17,1))),c,order)
    for t in range(len(plan)-1):
        j = order[t+3]
        a, b = rng.integers(0,256,size=(2,30))
        d = c[:,j//8].ravel()[:,None]+16*j
        u = plan[t+1]
        expected = np.maximum(u[a,b],np.maximum(u[a,d],u[b,d])).mean(axis=0)
        np.testing.assert_allclose(plan[t][a,b],expected)


def direct(x,book,bases,order,levels=None):
    best = np.zeros(len(x),dtype=int)
    predicted = np.full(len(x),-1.)
    for i,j in enumerate(order):
        codec, table = book[bases[j//2]]
        for k in range(2):
            idx = 2*j+k
            assert A.NEAR[idx]==j and A.FAR[idx]==8+(j//2)*2+k
            value = table[codec[x[:,A.FAR[idx]]%16], x[:,j]%16]
            best = np.where(value>predicted,idx,best)
            predicted = np.maximum(value,predicted)
        if levels is not None:
            steps = levels[i]
        else:
            active = {a//2 for a in order[i+1:]}
            capacity = int(np.prod([bases[a]**2 for a in active]))
            steps = min(256,65536//(2*(i+1)*capacity))
        predicted = np.rint(predicted*(steps-1))/(steps-1)
    return best


def check_registers(rng):
    x = (rng.integers(0,16,(1000,16))+16*np.arange(16)).astype(np.uint8)
    book = {n:(rng.integers(0,n,16),rng.uniform(size=(n,16))) for n in (2,3)}
    target = direct(x,book,[3]*4,list(range(8)),[4,14,14,64,64,128,128,256])
    np.testing.assert_array_equal(R.register(x,*book[3]), target)
    for count in range(4):
        for delta in range(4 if count else 1):
            bases = np.roll([3]*count+[2]*(4-count), delta)
            np.testing.assert_array_equal(I.mixed(x,book,bases),direct(x,book,bases,I.ORDER))
    z = (rng.integers(0,8,(1000,32))+8*np.arange(32)).astype(np.uint8)
    code, q = rng.integers(0,2,8), rng.uniform(size=(2,8))
    for cal in (True,False):
        pred = np.full(len(z),-1.)
        action = np.zeros(len(z),dtype=int)
        lo,hi = (q.min(),q.max()) if cal else (0.,1.)
        for i in range(16):
            val = q[code[z[:,i+16]%8],z[:,i]%8]
            action = np.where(val>pred,i,action)
            pred = np.maximum(pred,val)
            bins = 2**(i+1)//(i+1)-1
            grid = np.linspace(lo,hi,bins+1)
            pred = grid[np.argmin(np.abs(grid[:,None]-pred),axis=0)]
        np.testing.assert_array_equal(action,B.register(z,code,q,cal))


def check_stress(rng):
    from sklearn.cluster import KMeans
    table = rng.uniform(size=(17,17,2))
    c = rng.integers(0,16,(80,2,8))
    x = (rng.integers(0,16,(1000,16))+16*np.arange(16)).astype(np.uint8)
    w = np.bincount(c[:,0].ravel(),minlength=16)
    for name,schedule in A.SCHEDULES.items():
        bits = dict(lots=4,alternate=4,pipeline=2,waves=1)[name]
        if bits==4:
            code = np.arange(16)
        else:
            code = KMeans(2**bits, n_init=10, random_state=17).fit(
                table[:-1,:-1].reshape(16,-1),sample_weight=w).labels_
        q = np.stack([np.average(table[:16,:16].mean(-1)[code==v],axis=0,weights=w[code==v])
                      for v in range(2**bits)])
        value = np.rint(15*q[code[x[:,A.NEAR]%16],x[:,A.FAR]%16])
        order = np.argsort([schedule.index(int(far)) for far in A.FAR],kind="stable")
        expected = order[value[:,order].argmax(1)]
        actual = S.register(c,table,x,schedule,None,"success")
        if name=="alternate":
            np.testing.assert_array_equal(D.choose(x,table.mean(-1)),D.direct(x,table.mean(-1)))
        else:
            np.testing.assert_array_equal(expected,actual)


def check_addressing():
    sensors = np.broadcast_to(np.arange(8),(6,2,8))
    outcomes = (100*np.arange(6)[:,None,None] + np.arange(8)[:,None]*10+np.arange(8))[...,None]
    x,y = B.episodes(sensors,outcomes,10)
    fixture = np.arange(30)[:,None]//10*2+np.arange(16)//8
    np.testing.assert_array_equal(y[...,0],fixture*100+x[:,:16]%8*10+x[:,16:]%8)
    x,y = A.assign(outcomes,sensors,10,72986)
    expected = np.arange(60)[:,None]//10*100+x[:,A.NEAR]%16*10+x[:,A.FAR]%16
    np.testing.assert_array_equal(y[...,0],expected)


if __name__ == "__main__":
    gen = np.random.default_rng(8018)
    lineage()
    check_values(gen)
    check_registers(gen)
    check_stress(gen)
    check_addressing()
    print("PASS. Receipts, fixture summaries, action identities, pair values, backup and packed registers.")
