"""Frozen two-byte FetchSlide planner. Only the chosen physical load is scored."""
from hashlib import sha256
import os
from pathlib import Path

import numpy as np
import torch


TRAIN = 'b729288fc01f184a40b5016e9e62e212f9f61263ae6b556e72cd362b7e792aed'
TEST = '13d8f2663d25f15384752a5227ee8c3d3d8e3cd1529c10f8d42d70062499ba41'


def opened(path, expected):
    if sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f'Unexpected frozen physical archive {path}')
    return np.load(path, allow_pickle=False)


class Fetch:
    budget = 2

    def __init__(self, device):
        root = Path(os.environ.get('PUSHT_ARCHIVE_REPO', '.'))
        test = Path(os.environ.get('UNIFIED_FETCH_TEST', root/'runs/fetch_critic_20261219/actions.npz'))
        with opened(root/'build/fetch_pairing/rack/pickup.npz', TRAIN) as train, opened(test, TEST) as held:
            x = np.concatenate((train['xt'], held['x']))
            y = np.concatenate((train['yt'].reshape(-1,64), held['y']))
            centers = train['c']
            self.table = torch.as_tensor(train['t'][...,0], device=device, dtype=torch.float64)
            n = len(train['xt'])
        assert n == 48*48 and len(x) == n+64*128 and y.shape == (len(x),64)
        assert np.all((x >> 4) == np.arange(16)) and np.isin(y,[0,1]).all()
        self.x = torch.as_tensor(x, device=device, dtype=torch.long)
        self.y = torch.as_tensor(y, device=device, dtype=torch.float32)
        token = np.arange(256)
        cls = token % 16
        inputs = np.column_stack((np.eye(16)[cls], centers[cls], (token//16)/7.5-1, (token//128)*2-1))
        self.lookup = torch.as_tensor(inputs, device=device, dtype=torch.float32)
        self.train_ids = torch.arange(n, device=device)
        self.eval_ids = torch.arange(n,len(x),device=device)
        self.steps = torch.full((len(x),),14,device=device,dtype=torch.long)
        self.groups = torch.cat((-1-self.train_ids//48, (self.eval_ids-n)//128))

    def weights(self, steps):
        w = self.y.new_zeros(steps)
        w[-1] = 1
        return w

    def features(self, rows, clock, pool):
        return self.lookup[self.x[rows[:,None],pool]]

    def command(self, rows, kept):
        records = self.x[rows[:,None],kept]
        grid = records.new_full((len(rows),16),16)
        grid.scatter_(1, records >> 4, records % 16)
        forecasts = self.table[grid[:,:8,None],grid[:,None,8:]]
        return forecasts.flatten(1).argmax(1)

    def cost(self, rows, clock, kept):
        return 1-self.y[rows,self.command(rows,kept)]

    def metrics(self, rows, clock, kept):
        u = self.command(rows,kept)
        return dict(success=self.y[rows,u], command=u, both_roles=((kept[:,0]<8)&(kept[:,1]>=8)).float())


def load(variant, seed, device):
    if variant != 'pickup':
        raise ValueError(variant)
    return Fetch(device)
