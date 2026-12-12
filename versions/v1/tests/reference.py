import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from qaia.data import binary_array


class Checks(nn.Module):
    
    def __init__(self, H):
        super().__init__()
        H = binary_array(H, "H")
        self.m, self.n = H.shape
        degree = H.sum(axis=1)
        d = max(1, int(degree.max()))
        neighbors = np.full((self.m, d), self.n, dtype=np.int64)
        for m, row in enumerate(H):
            indices = np.flatnonzero(row)
            neighbors[m, :len(indices)] = indices
        self.register_buffer("neighbors", torch.from_numpy(neighbors), persistent=False)
        self.register_buffer("mask", torch.from_numpy(neighbors < self.n), persistent=False)

    def values(self, spins):
        padded = torch.cat((spins, torch.ones_like(spins[:, :1])), dim=1)
        return padded[:, self.neighbors]

    def products(self, spins):
        return self.values(spins).prod(dim=-1)

    def field(self, spins):
        v = self.values(spins)  
        left = F.pad(v.cumprod(-1)[..., :-1], (1, 0), value=1.0)
        right = F.pad(v.flip(-1).cumprod(-1).flip(-1)[..., 1:], (0, 1), value=1.0)
        contributions = (left * right * self.mask).flatten(1)
        index = self.neighbors.flatten().expand(spins.shape[0], -1)
        result = spins.new_zeros((spins.shape[0], self.n+1))
        return result.scatter_add(1, index, contributions)[:, :self.n]


def hard_spin(x):
    return torch.where(x >= 0, torch.ones_like(x), -torch.ones_like(x))


def surrogate_sign(x, training):
    hard = hard_spin(x)
    if not training:
        return hard
    soft = torch.tanh(2.0*x)
    return hard + (soft - soft.detach())


def logit_fraction(x):
    return torch.logit(torch.as_tensor(x, dtype=torch.float32).clamp(1e-4, 1-1e-4))


class UnfoldedDSB(nn.Module):
    def __init__(self, steps=50):
        super().__init__()
        if not 1 <= steps <= 50:
            raise ValueError("The QAIA iteration count must be between 1 and 50")
        self.steps = steps
        self.raw_dt = nn.Parameter(logit_fraction(torch.full((steps,), (.2-.02)/.48)))
        self.raw_p = nn.Parameter(logit_fraction(torch.linspace(.02, 1.0, steps)/1.5))
        self.raw_xi = nn.Parameter(logit_fraction(torch.full((steps,), .5/2)))
        self.raw_lam = nn.Parameter(logit_fraction(torch.linspace(.1, 1.5, steps)/8))
        self.raw_init = nn.Parameter(logit_fraction(.3))

    def schedules(self):
        return (.02 + .48*self.raw_dt.sigmoid(),
                1.5*self.raw_p.sigmoid(), 2*self.raw_xi.sigmoid(),
                8*self.raw_lam.sigmoid())

    def forward(self, llr, checks):
        r = llr / llr.abs().mean(dim=-1, keepdim=True).clamp_min(1e-8)
        x = .8*torch.tanh(self.raw_init.sigmoid()*r)
        y = torch.zeros_like(x)
        dt, p, xi, lam = self.schedules()
        for t in range(self.steps):
            s = surrogate_sign(x, self.training)
            force = r + .5*lam[t]*checks.field(s)
            y_new = y + dt[t]*((p[t]-1)*x + xi[t]*force)
            x_new = x + dt[t]*y_new  
            outside = (x_new.abs() > 1).to(x.dtype)
            if self.training:
                contact = torch.sigmoid(20*(x_new.abs()-1))
                outside = outside + (contact-contact.detach())
            x = x_new.clamp(-1, 1)
            y = y_new*(1-outside) 
        return x
