"""Replay the finite filter, packed interleaving and physical decision rule."""
import json
import unittest

import numpy as np

from scripts.aggregate_results import fetch_turn_compact as M

T = M.T
SAME = np.testing.assert_array_equal


class Filter(unittest.TestCase):
    def test_pose_uses_face_relative_frame(self):
        trace = np.zeros((1,2,3,20,20,15))
        degrees = np.array([-8.,0.,10.])[None,:]+np.array([0.,90.])[:,None]
        trace[0,:,:,0:16,-1,6] = np.cos(np.deg2rad(degrees))[:,:,None]
        trace[0,:,:,0:16,-1,9] = np.sin(np.deg2rad(degrees))[:,:,None]
        actual = M.rotate_target(dict(traces=trace))
        np.testing.assert_allclose(actual,np.array([[-8.,-8.],[0.,0.],[10.,10.]]),atol=1.e-10)

    def test_likelihood_merges_faces_and_respects_tags(self):
        obs = np.array([[2,136],[3,129],[130,3]],np.uint8)
        q = np.array([[0,1],[0,2],[1,0]])
        likelihood = M.evidence(obs,q)
        for t in range(256):
            face = t>>7
            p = (M.GRID[:,face]+1).astype(int)
            for k in range(3):
                total = 0
                hit = 0
                for row,classes in zip(obs,q):
                    for value in row.tolist():
                        if classes[value>>7]==k and (value&112)==(t&112):
                            total += 1
                            hit += (value&15)==(t&15)
                np.testing.assert_allclose(likelihood[t,p==k],(hit+.5)/(total+8))

    def test_prefix_and_byte_bound(self):
        gen = np.random.default_rng(10)
        table = gen.integers(0,8,(8,8,256),dtype=np.uint8)
        tokens = gen.integers(0,256,(80,8),dtype=np.uint8)
        altered = tokens.copy()
        altered[:,4:] ^= 255
        SAME(M.scan(table,tokens)[:,:5],M.scan(table,altered)[:,:5])
        history = M.scan(table,tokens).reshape(10,8,9)
        word = np.zeros((10,3),np.uint8)
        for t in range(8):
            for j in range(8):
                M.update(word,table,t,j,tokens[j::8,t])
                for i,row in enumerate(word):
                    z = int.from_bytes(row.tobytes(),"little")
                    states = [(z>>(3*k))&7 for k in range(8)]
                    SAME(states,[history[i,k,t+(k<=j)] for k in range(8)])
        with self.assertRaises(ValueError):
            M.update(word.astype(np.int64),table,0,1,tokens[:10,0])
        with self.assertRaises(ValueError):
            M.update(word,np.full_like(table,8),0,1,tokens[:10,0])

    def test_only_selected_prefix_is_used(self):
        rng = np.random.default_rng(71)
        k = 18
        a = dict(geometry=np.zeros((1,2,2)),first=rng.normal(size=(1,2,k,4,3)))
        b = dict(geometry=np.zeros((1,2,2)),first=rng.normal(size=(1,2,k,4,3)))
        y = np.zeros((k,16,10),bool)
        y[np.arange(k),4+np.arange(k)%4,:] = True
        model = dict(types=np.zeros((k,2),int),ratio=np.ones((8,2,3)))
        code = np.zeros(k,np.uint8)
        original = M.decide(model,code,a,b,y)
        SAME(original["corrected"]//4,np.ones((k,10),int))
        b["first"][:,:,:,[0,2,3]] = np.nan
        other = M.decide(model,code,a,b,y)
        SAME(original["corrected"],other["corrected"])


@unittest.skipUnless((M.OUT/"compact_scores.json").is_file() and
                     all((T.WORK/f"{s}.npz").is_file() for s in ("train","dev")),
                     "Requires two-stage development bank and frozen control")
class PhysicalReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scores = json.loads((M.OUT/"compact_scores.json").read_text())
        with np.load(M.FROZEN) as data:
            cls.model = dict(data)
        cls.tr = T.measurements(T.read("train"))
        cls.dev = T.measurements(T.read("dev"))

    def test_train_only_refit(self):
        bank = T.read("train")
        x = self.tr["tokens"].reshape(-1,8)
        target = M.rotate_target(bank)
        arrays,choice,lost = M.fit_model(x,target,np.repeat(np.arange(96)%4,18))
        for key,array in self.model.items():
            if key == "edges":
                # A quantile can round to the adjacent double. Every class must stay identical.
                np.testing.assert_array_max_ulp(array, arrays[key], maxulp=1)
                SAME(np.digitize(target, array), np.digitize(target, arrays[key]))
            else:
                SAME(array,arrays[key])
        fit = json.loads(M.FIT.read_text())
        SAME(lost,fit["loss"])
        self.assertEqual(choice,fit["choice"])
        for p,digest in self.scores["sources"].items():
            self.assertEqual(T.sha(T.ROOT/p),digest)

    def test_packed_word_replay(self):
        world = M.S.assignments(48)[:,0]
        for i,assignment in enumerate(world):
            z = 0
            for t in range(8):
                for j,w in enumerate(assignment):
                    v = self.dev["tokens"][i,w,t]
                    before = (z>>(3*j))&7
                    nxt = int(self.model["table"][t,before,v])
                    z ^= (before^nxt)<<(3*j)
            self.assertEqual(z.to_bytes(3,"little").hex(),self.scores["words"][i])

    def test_direct_decision_replay(self):
        codes = np.zeros(864,dtype=np.uint8)
        for t,x in enumerate(self.dev["tokens"].reshape(-1,8).T):
            codes = self.model["table"][t,codes,x]
        SAME(codes,self.scores["codes"])
        measured = T.utility(self.tr,30,10)
        obs = np.asarray(self.scores["commands"]["corrected"])
        base = np.asarray(self.scores["commands"]["committed"])
        for f in range(2):
            label = self.model["types"][:,f]
            freq = np.bincount(label,minlength=3)/len(label)
            counts = self.model["counts"][:,f].astype(float)+.5
            ratio = counts/counts.sum(axis=1,keepdims=True)/freq
            geometry = np.repeat(self.tr["geometry"][:,f],18,0)
            motion = self.tr["first"][:,f].reshape(-1,4,3)
            values = measured[:,f].reshape(-1,16,5)
            permitted = values.reshape(-1,4,4,5).any(2)
            for i,q in enumerate(codes):
                d = np.square(geometry-self.dev["geometry"][i//18,f]).sum(1)
                wg = np.exp(-d*.5)*ratio[q,label]
                action = (wg[:,None,None]*values).sum(0).argmax(0)
                SAME(action,base[i,5*f:5*f+5])
                first = (wg[:,None,None]*permitted).sum(0).argmax(0)
                selected = obs[i,5*f:5*f+5]
                SAME(first,selected//4)
                for j in np.unique(first):
                    scale = np.array([2.,2.,1.])
                    point = self.dev["first"][i//18,f,i%18,j]
                    mag = (np.rint(motion[:,j]*scale)-np.rint(point*scale))/2.
                    w = wg*np.exp(-.5*np.square(mag).sum(1))
                    table = values[:,4*j:4*j+4].reshape(-1,20)
                    pick = (w[:,None]*table).sum(axis=0).reshape(4,5).argmax(0)
                    SAME(pick[first==j],selected[first==j]%4)

    def test_report_and_grouping(self):
        a = np.asarray(self.scores["commands"]["corrected"]).reshape(48,18,2,5)
        val = T.utility(self.dev,30,10).transpose(0,2,1,4,3)
        hits = np.take_along_axis(val,a[...,None],axis=4).mean((1,2,3,4))
        state = val.max(4).mean((1,2,3))
        summary = self.scores["stats"]
        np.testing.assert_allclose(hits,summary["corrected"]["families"])
        paired = state-hits
        np.testing.assert_allclose(paired,summary["headroom"]["families"])
        idx = np.random.default_rng(191223).integers(48,size=(20_000,48))
        np.testing.assert_allclose(np.quantile(paired[idx].mean(1),[.025,.975]),summary["headroom"]["ci"])


if __name__=="__main__":
    unittest.main()
