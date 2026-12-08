import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .data import binary_array
from .ops import ParityField


class Checks(nn.Module):
    def __init__(self, H):
        super().__init__()
        H = binary_array(H, "H")
        self.m, self.n = H.shape
        rows, columns = np.nonzero(H)
        degree = np.bincount(rows, minlength=self.m)
        maximum = max(1, int(degree.max()))
        neighbors = np.full((self.m, maximum), self.n, dtype=np.int64)
        offsets = np.cumsum(degree)-degree
        positions = np.arange(len(rows))-np.repeat(offsets, degree)
        neighbors[rows, positions] = columns
        self.register_buffer("neighbors", torch.from_numpy(neighbors), persistent=False)
        self.register_buffer("mask", torch.from_numpy(neighbors < self.n), persistent=False)

    def values(self, spins):
        return F.pad(spins, (0, 1), value=1.)[:, self.neighbors]

    def products(self, spins):
        return self.values(spins).prod(dim=-1)

    def field(self, spins):
        if torch.is_grad_enabled() and spins.requires_grad:
            return ParityField.apply(spins, self.neighbors, self.mask)
        values = self.values(spins)
        contributions = values.prod(-1, keepdim=True)*values*self.mask
        indices = self.neighbors.flatten().expand(spins.shape[0], -1)
        result = spins.new_zeros((spins.shape[0], self.n+1))
        result.scatter_add_(1, indices, contributions.flatten(1))
        return result[:, :self.n]
