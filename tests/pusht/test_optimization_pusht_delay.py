import unittest
import torch

from scripts.train_scorer.optimization_pusht_delay import schedule
from scripts.prepare_data.optimization_pusht_tables import P,F,project,replace_frames,build,validate


class TestDelay(unittest.TestCase):
    def test_permutation(self):
        inc=schedule('increasing')
        shuffle=schedule('shuffled')
        self.assertEqual(inc,[5]*6+[10]*6+[20]*6+[30]*6+[0]*6)
        self.assertEqual(sorted(inc),sorted(shuffle))
        self.assertNotEqual(inc,shuffle)
        self.assertEqual(shuffle[-6:],[0]*6)
        self.assertEqual(schedule('native'),[0]*30)

    def test_rgb_edits_overlap(self):
        z=torch.arange(14).view(2,7,1)
        idx=torch.tensor([[1,2,3],[3,4,5]])
        new=torch.tensor([[3,4,5],[1,2,3]])
        r=replace_frames(z,torch.arange(2),idx,new,torch.full((2,3,1),-1),torch.full((2,3,1),-2))
        self.assertEqual(r[:,:,0].tolist(),[[0,-1,-1,-2,-2,-2,6],[7,-2,-2,-2,-1,-1,13]])
        self.assertEqual(z.flatten().tolist(),list(range(14)))

    def test_all_horizons_direct(self):
        torch.manual_seed(731)
        width=160
        q=torch.tensor([8,9])
        z=torch.randn(2,22,width)
        bases=dict(mean=torch.randn(width),std=1+torch.rand(width),proj_mean=torch.randn(width),
                   proj=torch.randn(width,P.RANK)*.1,target_mean=torch.randn(2,width),
                   out_basis=torch.linalg.qr(torch.randn(width,P.RANK)).Q)
        d=dict(q=q,actions=torch.randn(2,22,2),gram=bases['out_basis'].T@bases['out_basis'])
        original=dict(**d,**project(z,q,bases))
        edited=z.clone()
        edited[:,:2]+=.3
        altered=dict(**d,**project(edited,q,bases))
        reader=P.Predictor(hidden=16).eval()
        tables,calls=build(reader,altered,width)
        self.assertEqual(calls,2*(3+6+10)+15)
        self.assertEqual(set(tables),set(range(F.FIRST,10)))
        self.assertTrue(torch.all(tables[9][0]==0))
        validate(reader,altered,tables,edited,bases,original)
        edited[0,12]+=4
        changed=project(edited,q,bases)
        self.assertFalse(torch.equal(changed['y'][0,6,0],altered['y'][0,6,0]))
        self.assertTrue(torch.equal(changed['y'][0,6,1],altered['y'][0,6,1]))


if __name__=='__main__':
    unittest.main()
