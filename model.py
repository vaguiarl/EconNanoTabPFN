"""Cell transformer matching Prior Labs' two-feature teaching architecture.

Independent implementation. See README for the course notebook and dimensions.
"""
import torch
from torch import nn

ARMS = ("lines", "ces", "qrum", "mix")

class Block(nn.Module):
    def __init__(self, width=48):
        super().__init__()
        self.within = nn.MultiheadAttention(width, 4, batch_first=True)
        self.across = nn.MultiheadAttention(width, 4, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(width, 4*width), nn.GELU(), nn.Linear(4*width, width))
        self.norm = nn.ModuleList(nn.LayerNorm(width) for _ in range(3))

    def forward(self, cells, n):
        b, r, c, e = cells.shape
        rows = cells.flatten(0, 1)
        rows = self.norm[0](rows + self.within(rows, rows, rows)[0])
        columns = rows.view(b, r, c, e).transpose(1, 2).reshape(b*c, r, e)
        context = columns[:, :n]
        columns = self.norm[1](columns + self.across(columns, context, context)[0])
        return self.norm[2](columns + self.ff(columns)).view(b, c, r, e).transpose(1, 2)

class Nano(nn.Module):
    def __init__(self):
        super().__init__()
        self.numeric = nn.Linear(1, 48)
        self.label = nn.Linear(1, 48)
        self.blocks = nn.ModuleList(Block() for _ in range(2))
        self.readout = nn.Sequential(nn.Linear(48, 192), nn.GELU(), nn.Linear(192, 2))

    def forward(self, x, y, query):
        n = x.size(1)
        values = torch.cat((x, query), dim=1)
        values = (values - x.mean(1, keepdim=True)) / (x.std(1, keepdim=True) + 1.e-8)
        labels = torch.cat((y*2-1, torch.zeros_like(query[..., 0])), dim=1)
        cells = torch.cat((self.numeric(values[..., None]), self.label(labels[..., None, None])), dim=2)
        for layer in self.blocks:
            cells = layer(cells, n)
        return self.readout(cells[:, n:, -1])

def ces_log_odds(log_prices, elasticity, taste_logit):
    """Utility weights alpha, 1-alpha. taste_logit = log(alpha/(1-alpha))."""
    return elasticity*taste_logit + (1-elasticity)*(log_prices[...,0] - log_prices[...,1])

def neither(fees, values):
    return (fees >= values).all(-1).float()

def sample(arm, b, r, g):
    """Each batch element is a fresh table with its own latent parameters."""
    def z(*dims):
        return torch.randn(*dims, generator=g)
    def u(*dims):
        return torch.rand(*dims, generator=g)
    if arm == "lines":
        a, slope = z(b,1), z(b,1)
        first = z(b,r)
        boundary = a + slope*first
        second = boundary + z(b,r)
        y = second + .1*z(b,r) > boundary
        return torch.stack((first, second), -1), y.float()
    if arm == "ces":
        # A stable consumer with noisy share comparisons.
        sigma = torch.exp(-1.4 + 2.4*u(b,1))
        taste = .75*z(b,1)
        x = z(b,r,2)
        return x, (ces_log_odds(x, sigma, taste) + .1*z(b,r) > 0).float()
    if arm == "qrum":
        # Monetary units centered at a reference fee. Population fixed within table.
        mean = .6 + .8*z(b,1,2)
        corr = -.6 + 1.4*u(b,1)
        shocks = z(b,r,2)
        v = mean + torch.stack((shocks[...,0], corr*shocks[...,0] +
                                (1-corr.square()).sqrt()*shocks[...,1]), -1)
        fees = z(b,r,2)
        return fees, neither(fees, v)
    if arm == "mix":
        assert b % 2 == 0
        left, right = (sample(kind, b//2, r, g) for kind in ("ces", "qrum"))
        return tuple(torch.cat(pair, dim=0) for pair in zip(left, right))
    raise ValueError(arm)
