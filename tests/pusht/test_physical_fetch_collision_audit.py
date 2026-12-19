"""Fixture and observation checks on seeded two-puck FetchSlide cases."""
import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np

READY=all(importlib.util.find_spec(k) for k in ("gymnasium","gymnasium_robotics","mujoco"))
if READY:
    from scripts.aggregate_results import physical_fetch_collision_audit as audit


def calibrations(e,d):
    raw=d["cal_traces"]
    n=len(raw)
    xyz=raw[...,3:9].reshape(n,2,3,8,26,2,3)
    center=e.model.body("table0").pos
    half=e.model.geom("table0").size
    margin=(abs(xyz[...,:2]-center[:2])-half[:2]).max(-1)
    off=(margin>0).any((-1,-2))
    low=(xyz[...,2]<.39).any((-1,-2))
    occurrences=[]
    for i,obj,profile,speed in np.argwhere(off|low):
        occurrences.append(dict(seed=int(d["seed"][i]),obj=int(obj),profile=int(profile),speed=int(audit.CAL[speed]),
            in_first_eight=bool(obj*8+speed in d["order"][i,:8]),
            overhang_mm=1000*margin[i,obj,profile,speed].max(),minimum_height=xyz[i,obj,profile,speed,:,:,2].min()))
    expanded=0
    exposed=0
    for i in range(n):
        for j in range(9):
            rows=np.concatenate(((off|low)[i,0,j//3],(off|low)[i,1,j%3]))
            expanded+=int(rows.any())
            exposed+=int(rows[d["order"][i,:8]].any())
    return dict(exits=int(off.sum()),falls=int(low.sum()),cases=occurrences,
                with_any_exit_first_8=exposed,with_any_exit_all_16=expanded,streams=n*9)


@unittest.skipUnless(READY,"FetchSlide dependencies required")
class Audit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.e=audit.fork()

    @classmethod
    def tearDownClass(cls):
        cls.e.close()

    def test_preparation(self):
        s,h=audit.fixture(self.e,25107)
        self.assertEqual(h.shape,(4,9))
        self.assertAlmostEqual(h[-1,6]-h[-1,3],.20,delta=.002)
        for profile in [((.03,1.2),(.2,3.)),((.2,3.),(.03,1.2))]:
            audit.configure(self.e,profile)
            audit.reset(self.e,s)
            audit.CHECK(audit.sense(self.e),h[-1])
            self.assertTrue(np.linalg.norm(self.e.data.qvel[-12:])>0.)

    def test_collisions_observe_far_via_near(self):
        s,h=audit.fixture(self.e,25101)
        p=audit.draws(25101)[0][:,1,:]
        trace,first,impulse,violation=audit.trajectory(self.e,s,.85,p,h[-1],True)
        self.assertTrue(0<=first[2]<first[0] and first[1]<0)
        self.assertTrue(impulse[0]>0 and impulse[2]>0 and impulse[1]==0)
        self.assertFalse(violation)
        self.assertEqual(trace.shape,(26,18))

    def test_exit_by_center_and_height(self):
        e=self.e
        x,y,z=e.model.body("table0").pos
        half=e.model.geom("table0").size[0]
        data=np.array([[x+half-.00001,y,.39],[x+half+.00001,y,.42],[x,y,.389]])
        audit.CHECK(audit.invalid(e,data),[False,True,True])

    def test_repeat_without_robot_push(self):
        for seed in (25107,25307):
            out=audit.idle(self.e,seed)
            self.assertFalse(out["success"].any())
            self.assertFalse(out["violation"].any())

    def test_sibling_physics_independent(self):
        q,order=audit.draws(25308)
        self.assertEqual(q.shape,(2,3,2))
        self.assertTrue(np.all(q[:,:,:1]>=.03) and np.all(q[:,:,:1]<=.20))
        self.assertTrue(np.all(q[:,:,1]>=1.2) and np.all(q[:,:,1]<=3.))
        audit.CHECK(np.sort(order),np.arange(16))

    def test_input_alignment(self):
        from scripts.aggregate_results import physical_fetch_collision as policy
        rng=np.random.default_rng(54321)
        x=rng.normal(size=(5,2,3,8,26,18))
        h=rng.normal(size=(5,2,4,9))
        d=dict(cal_traces=x,cal_history=h,order=np.array([rng.permutation(16) for _ in range(5)]),
               success=np.zeros((5,9,16,5)))
        # Distinct channel and speed tags make an accidental swap visible.
        z=np.empty((5,2,3,8))
        for i,j,k,l in np.ndindex(z.shape):
            z[i,j,k,l]=x[i,j,k,l,-1,3+3*j]-h[i,j,-1,3+3*j]
        edges=np.percentile(z,np.arange(1,16)*100/16,axis=(0,1,2))
        for m in (8,16):
            _,inputs,_=policy.inputs(d,d,m)
            for row,obs in enumerate(inputs):
                reset,combination=divmod(row,9)
                for col,code in enumerate(obs):
                    o,s=divmod(d["order"][reset,col],8)
                    p=combination//3 if o==0 else combination%3
                    b=np.count_nonzero(z[reset,o,p,s]>=edges[:,s])
                    self.assertEqual(code,128*o+16*s+b)


if __name__=="__main__":
    if "--exposure" in sys.argv:
        env=audit.fork()
        try:
            findings={split:calibrations(env,audit.read(split)[0]) for split in audit.SPLITS}
            findings["source"]=audit.digest(Path(__file__))
            audit.save("exposure",findings)
            print(findings)
        finally:
            env.close()
    else:
        unittest.main()
