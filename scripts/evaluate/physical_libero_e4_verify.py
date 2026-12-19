"""Independent wall-clock schedules, direct pixel distances and outcome replay for E4."""
from itertools import combinations
from pathlib import Path
import json

import numpy as np

from scripts.evaluate import physical_libero as f
from scripts.evaluate import physical_libero_e4 as e


def direct_dists():
    packets = []
    for seed in (*f.FIT,*f.VAL):
        with np.load(e.e3.WORK/f"rgb_saved/seed_{seed}.npz",allow_pickle=False) as z:
            original = z["rgb"]
        with np.load(e.data.CACHE/f"seed_{seed}.npz",allow_pickle=False) as z:
            extra = z["rgb"]
        packets.append(np.concatenate((original[:,:7],extra,original[:,-4:]),1))
    x = np.concatenate(packets)
    out = np.empty((48,36,31),dtype=np.int64)
    for i,image in enumerate(x[36:]):
        image = image.astype(np.int32)
        for j,example in enumerate(x[:36]):
            delta = image-example
            out[i,j] = (delta*delta).sum((1,2,3))
    return out


def verify():
    folder = e.data.OUT
    report = json.loads((folder/"summary.json").read_text())
    assert report["source"] == f.sha(Path(e.__file__))
    assert report["archive"] == f.sha(folder/"evidence.npz")
    d = direct_dists()
    record = {}
    with np.load(folder/"evidence.npz",allow_pickle=False) as z:
        record.update({k:z[k] for k in z.files})
    native, precision = [], []
    for seed in (*f.FIT,*f.VAL):
        info = json.loads((f.OUT/f"families/seed_{seed}.json").read_text())
        for sibling in info["siblings"]:
            row = sibling["choices"]
            native.append([[a["reward"] for a in row]])
            precision.append([[a["reward"] and abs(a["position"][1]-g)<=.009 for a in row]
                              for g in (.18,.21,.24)])
    n_pairs, writes, n_bounds = 0,0,0
    for name,items in (("original_goal",native),("precision",precision)):
        all_rows = np.array(items)
        y, table = all_rows[:36],all_rows[36:]
        def decode(ids):
            dist = d[:,:,-4:].sum(2)+d[:,:,list(ids)].sum(2)
            mask = dist <= np.sort(dist,axis=1)[:,4:5]
            return np.einsum("ij,jga->iga",mask.astype(np.int64),y).argmax(-1)
        def acc(commands):
            return table[np.arange(48)[:,None],np.arange(table.shape[1]),commands]
        for extra in (0,5,10):
            prefix = name+"_"+str(extra)+"_"
            labels = report["observations"][name][str(extra)]["metrics"]
            order = record[prefix+"order"]
            size = 7+2*extra
            shape = (48,12,table.shape[1])
            pair_index = {pair:i for i,pair in enumerate(combinations(range(size),2))}
            pairs = np.stack([decode(pair) for pair in pair_index],1)
            singles = np.stack([decode((i,)) for i in range(size)],1)
            assert np.array_equal(pairs,record[prefix+"pairs"])
            assert np.array_equal(singles,record[prefix+"singles"])
            n_pairs += pairs.size
            for k, ids in (("stream_long",range(7)),("stream_all",range(size)),("recent",())):
                assert np.array_equal(record[prefix+"action_"+k],decode(ids).repeat(12,0))
            ceilings = np.stack([acc(a) for a in pairs.transpose(1,0,2)])
            all_sizes = np.concatenate([ceilings,np.stack([acc(a) for a in singles.transpose(1,0,2)]),acc(decode(()))[None]])
            for label, achieved in (("pair_per_goal",ceilings.max(0)),("any_width_per_goal",all_sizes.max(0)),
                                    ("reservoir",ceilings.mean(0))):
                np.testing.assert_allclose(labels[label]["by_family"],achieved.reshape(16,-1).mean(1)*100,atol=1e-12)
                n_bounds += 1
            for goal in (None,*range(table.shape[1])):
                path = record[prefix+"path_"+str(goal)]
                key = "causal" if goal is None else "advance"
                commands = record[prefix+"action_"+key].reshape(shape)
                for row,history in enumerate(path):
                    assert np.array_equal(history[0],order[row,:2])
                    for t,(a,b) in enumerate(zip(history,history[1:]),2):
                        assert len(set(b))==2 and set(b)<={*a,order[row,t]}
                        writes += 1
                    i,j = divmod(row,12)
                    proposed = pairs[i,pair_index[tuple(sorted(history[-1]))]]
                    if goal is None:
                        np.testing.assert_array_equal(proposed,commands[i,j])
                    else:
                        assert proposed[goal]==commands[i,j,goal]
            for key,commands in record.items():
                if key.startswith(prefix+"action_"):
                    label = key[len(prefix+"action_"):]
                    achieved = np.take_along_axis(table[:,None],commands.reshape(*shape,1),axis=3)[...,0]
                    np.testing.assert_allclose(labels[label]["by_family"],achieved.reshape(16,-1).mean(1)*100,atol=1e-12)
    return dict(summary=f.sha(folder/"summary.json"),script=f.sha(Path(__file__)),pair_decisions=n_pairs,
                verified_causal_writes=writes,verified_bounds_and_reservoir=n_bounds)


if __name__ == "__main__":
    output = verify()
    dest = e.data.OUT/"verification.json"
    if dest.exists():
        assert output == json.loads(dest.read_text())
    else:
        with dest.open("x") as h:
            h.write(json.dumps(output,indent=2)+"\n")
    print(output)
