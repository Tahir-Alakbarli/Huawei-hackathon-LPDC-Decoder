
import torch
from torch.autograd.function import once_differentiable
from torch.nn import functional as F


def hard_spin(x):
    return torch.where(x >= 0, torch.ones_like(x), -torch.ones_like(x))


class SurrogateSign(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(torch.tanh(2*x))
        return hard_spin(x)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        (soft,) = ctx.saved_tensors
        return grad * (2*(1-soft.square()))


class InelasticWall(torch.autograd.Function):
    @staticmethod
    def forward(ctx, position, momentum):
        inside = position.abs() <= 1
        contact = torch.sigmoid(20*(position.abs()-1))
        ctx.save_for_backward(position, momentum, inside, contact)
        return position.clamp(-1, 1), momentum*inside

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_position, grad_momentum):
        position, momentum, inside, contact = ctx.saved_tensors
        contact_grad = 20*contact*(1-contact)*position.sign()
        dx = grad_position*inside - grad_momentum*momentum*contact_grad
        dy = grad_momentum*inside
        return dx, dy


class ParityField(torch.autograd.Function):
    
    @staticmethod
    def forward(ctx, spins, neighbors, mask):
        n = spins.shape[1]
        values = F.pad(spins, (0, 1), value=1.)[:, neighbors]
        inverse = values.reciprocal()
        products = values.prod(dim=-1, keepdim=True)
        contributions = products*inverse*mask
        indices = neighbors.flatten().expand(spins.shape[0], -1)
        result = spins.new_zeros((spins.shape[0], n+1))
        result.scatter_add_(1, indices, contributions.flatten(1))
        ctx.n = n
        ctx.save_for_backward(inverse, products, neighbors, mask)
        return result[:, :n]

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        inverse, products, neighbors, mask = ctx.saved_tensors
        edge_grad = F.pad(grad, (0, 1), value=0.)[:, neighbors]
        weighted = edge_grad*inverse*mask
        contributions = products*inverse*(weighted.sum(-1, keepdim=True)-weighted)*mask
        indices = neighbors.flatten().expand(grad.shape[0], -1)
        result = grad.new_zeros((grad.shape[0], ctx.n+1))
        result.scatter_add_(1, indices, contributions.flatten(1))
        return result[:, :ctx.n], None, None
