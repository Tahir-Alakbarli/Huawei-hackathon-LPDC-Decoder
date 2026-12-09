
import torch
from torch import nn

from .ops import SurrogateSign, InelasticWall, hard_spin


def logit_fraction(value):
    return torch.logit(torch.as_tensor(value, dtype=torch.float32).clamp(1e-4, 1-1e-4))


class UnfoldedDSB(nn.Module):
    def __init__(self, steps=50):
        super().__init__()
        if not 1 <= steps <= 50:
            raise ValueError("QAIA iteration count must be between 1 and 50")
        self.steps = steps
        self.raw_dt = nn.Parameter(logit_fraction(torch.full((steps,), (.2-.02)/.48)))
        self.raw_p = nn.Parameter(logit_fraction(torch.linspace(.02, 1., steps)/1.5))
        self.raw_xi = nn.Parameter(logit_fraction(torch.full((steps,), .5/2)))
        self.raw_lam = nn.Parameter(logit_fraction(torch.linspace(.1, 1.5, steps)/8))
        self.raw_init = nn.Parameter(logit_fraction(.3))

    def schedules(self):
        return (.02+.48*self.raw_dt.sigmoid(), 1.5*self.raw_p.sigmoid(),
                2*self.raw_xi.sigmoid(), 8*self.raw_lam.sigmoid())

    def forward(self, llr, checks):
        r = llr/llr.abs().mean(-1, keepdim=True).clamp_min(1e-8)
        x = .8*torch.tanh(self.raw_init.sigmoid()*r)
        y = torch.zeros_like(x)
        dt, pump, force_scale, penalty = self.schedules()
        for t in range(self.steps):
            spins = SurrogateSign.apply(x) if self.training else hard_spin(x)
            force = r+.5*penalty[t]*checks.field(spins)
            y_new = y+dt[t]*((pump[t]-1)*x+force_scale[t]*force)
            x_new = x+dt[t]*y_new
            if self.training:
                x, y = InelasticWall.apply(x_new, y_new)
            else:
                inside = x_new.abs() <= 1
                x, y = x_new.clamp(-1, 1), y_new*inside
        return x


class UnfoldedCIM(nn.Module):
    def __init__(self, steps=50):
        super().__init__()
        if not 1 <= steps <= 50:
            raise ValueError("QAIA iteration count must be between 1 and 50")
        self.steps = steps
        self.raw_dt = nn.Parameter(logit_fraction(torch.full((steps,), .25)))
        self.raw_p = nn.Parameter(logit_fraction(torch.linspace(1/steps, 1, steps)/1.5))
        self.raw_xi = nn.Parameter(logit_fraction(torch.full((steps,), .5)))
        self.raw_lam = nn.Parameter(logit_fraction(torch.linspace(8/steps, 8, steps)/16))
        self.raw_init = nn.Parameter(logit_fraction(.3/2))
        self.restarts = 1
        self.selection_weight = 1.

    def schedules(self):
        return (self.raw_dt.sigmoid(), 1.5*self.raw_p.sigmoid(),
                4*self.raw_xi.sigmoid(), 16*self.raw_lam.sigmoid())

    def forward(self, llr, checks):
        r = llr/llr.abs().mean(-1, keepdim=True).clamp_min(1e-8)
        if not self.training and self.restarts == 6:
            batch, n = r.shape
            gains = r.new_tensor((.25, .5, 1., 1.5, 2., 4.)).reshape(6, 1, 1)
            x = (.8*torch.tanh(gains*(2*self.raw_init.sigmoid())*r.unsqueeze(0))).reshape(6*batch, n)
            r = r.repeat(6, 1)
        else:
            x = .8*torch.tanh((2*self.raw_init.sigmoid())*r)
        dt, pump, force_scale, penalty = self.schedules()
        for t in range(self.steps):
            spins = SurrogateSign.apply(x) if self.training else hard_spin(x)
            force = r+.5*penalty[t]*checks.field(spins)
            x = (x+dt[t]*((pump[t]-1)*x+force_scale[t]*force)).clamp(-1, 1)
        if not self.training and self.restarts == 6:
            spins = hard_spin(x)
            violations = (checks.products(spins)<0).sum(-1).reshape(6, batch)
            channel = (-(r.double()*spins.double()).sum(-1)).reshape(6, batch)
            selected = (channel+self.selection_weight*violations).argmin(0)
            x = x.reshape(6, batch, n)[selected, torch.arange(batch, device=x.device)]
        return x
