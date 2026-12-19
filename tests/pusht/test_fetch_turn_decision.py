import json
import unittest

import numpy as np
import torch
from torch import nn

from scripts.aggregate_results import fetch_turn_decision as D
from scripts.aggregate_results import fetch_turn_three_bits as B

T = D.T


class ActionModelTests(unittest.TestCase):
    def test_ignore_unexecuted_paths(self):
        torch.manual_seed(8)
        nets = nn.ModuleList([D.network(12),D.network(19)])
        rng = np.random.default_rng(442)
        test = dict(first=rng.normal(size=(1,2,18,4,3)),geometry=rng.normal(size=(1,2,2)))
        _,_,norm = D.inputs(test,None)
        action = D.deploy(nets,test,None,norm)
        for i in range(4):
            noisy = test["first"].copy()
            noisy[:,:,:,i,:] += 1e3
            changed = D.deploy(nets,dict(test,first=noisy),None,norm)
            np.testing.assert_array_equal(action//4,changed//4)
            np.testing.assert_array_equal(action[action//4!=i],changed[action//4!=i])

    def test_prefix_feedback(self):
        y = np.zeros((2,4,4,10),int)
        y[0,0,0] = 1
        y[1,0,1] = 1
        obs = np.zeros((2,2,4,3))
        code = np.zeros(2,int)
        self.assertEqual(D.D.ideal(y,obs,code),10)
        obs[:,1,0] = 1
        self.assertEqual(D.D.ideal(y,obs,code),20)
        act = np.zeros((2,10),int)
        self.assertAlmostEqual(D.hybrid(y,obs,code,act),20/180)
        act[1,:] = 4
        with self.assertRaises(AssertionError):
            D.hybrid(y,obs,code,act)

    def test_packed_code(self):
        rng = np.random.default_rng(5355)
        codes = np.arange(18)%8
        tokens = np.tile(np.arange(18)[:,None],(1,8))
        table = B.construct(tokens,codes,codes)
        ids = rng.integers(0,18,size=(24,8))
        np.testing.assert_array_equal(B.packed(table,tokens,ids),codes[ids])

    @unittest.skipUnless((T.OUT/"decision_live.json").exists(),"Full archived physical study required")
    def test_certificate(self):
        cap,three,live = (json.loads((T.OUT/(k+".json")).read_text())
                          for k in ("capacity","three_bits","decision_live"))
        assert live["archive"]==T.sha(T.OUT/"decision.json")
        self.assertEqual(live["deliveries"],288)
        losses = 0
        for a,b in zip(cap["rows"],three["rows"],strict=True):
            low = max(a["corrected"]["messages"]-8,0)
            self.assertEqual(b["perfect"]-b["total"],low)
            self.assertLessEqual(max(a["corrected"]["sizes"][:-1]),8)
            losses += low
        self.assertEqual(losses,14)

    @unittest.skipUnless((T.WORK/"dev.npz").is_file(), "Requires the generated FetchTurn development bank")
    def test_frozen_fits(self):
        dec,model = (json.loads((T.OUT/(k+".json")).read_text()) for k in ("decoding","decision"))
        test = T.measurements(T.read("dev"))
        for name,r in model["receipts"].items():
            fit = T.WORK/(name+"_decision.pt")
            self.assertEqual(r["sha256"],T.sha(fit))
            data = torch.load(fit,weights_only=True,map_location="cpu")
            nets = nn.ModuleList([D.network(12),D.network(19)])
            nets.load_state_dict(data["model"])
            tag = name if name.startswith("gru") else name.split("_")[0]
            z = np.array(dec["codes"][tag])
            act = D.deploy(nets,test,None if tag=="empty" else z,data["norm"])
            np.testing.assert_array_equal(act,model["commands"][name])
            stat = model["stats"][name]
            for field in ("rate","first_loss","suffix_loss"):
                self.assertTrue(np.all(np.array(stat[field]["families"])>=-1e-10))
            total = sum(np.array(stat[k]["families"]) for k in ("rate","first_loss","suffix_loss"))
            np.testing.assert_allclose(total,dec["stats"][tag]["ideal"]["families"])
