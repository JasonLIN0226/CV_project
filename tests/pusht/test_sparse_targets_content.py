import unittest
import torch

from scripts.aggregate_results.sparse_targets_content import components


class ComponentTests(unittest.TestCase):
    def test_identical_error(self):
        e = torch.arange(6,dtype=torch.float64).reshape(2,3,1).repeat_interleave(3,dim=0)
        v = components(e)
        torch.testing.assert_close(v["loss"],v["shared"])
        self.assertEqual(v["centered"].abs().max(),0)

    def test_opposite_errors(self):
        e = torch.tensor([.1,.3,.5],dtype=torch.float64).reshape(3,1,1)
        a,b = components(e),components(e-.3)
        self.assertAlmostEqual(float(a["shared"].mean()),.09)
        self.assertAlmostEqual(float(b["shared"].mean()),0.)
        torch.testing.assert_close(a["centered"],b["centered"])
