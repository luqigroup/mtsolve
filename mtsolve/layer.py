"""The torch layer shared by :class:`~mtsolve.MT2D` and :class:`~mtsolve.MT3D`."""

from __future__ import annotations

import torch
from torch.autograd.function import once_differentiable


class ForwardMap(torch.autograd.Function):
    """``m`` ``(B, n_cells)`` to ``op``'s data; the backward pass is ``op.vjp``, by adjoint
    solves. Differentiable once."""

    @staticmethod
    def forward(ctx, m, op):
        if m.dtype != torch.float64:
            raise ValueError(f"m must be float64; got {m.dtype}")
        mn = m.detach().cpu().numpy().copy()
        states = op.solve(mn, keep=ctx.needs_input_grad[0])
        ctx.op, ctx.m, ctx.device = op, mn, m.device
        ctx.states = states if ctx.needs_input_grad[0] else None
        return torch.from_numpy(op.data(mn, states)).to(m.device)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        g = ctx.op.vjp(ctx.m, ctx.states, grad.detach().cpu().numpy())
        ctx.states = ctx.m = None
        return torch.from_numpy(g).to(ctx.device), None


def apply(op, m: torch.Tensor) -> torch.Tensor:
    """``op``'s data for ``m`` ``(n_cells,)`` or ``(B, n_cells)``."""
    if m.dim() == 1:
        return ForwardMap.apply(m.unsqueeze(0), op)[0]
    return ForwardMap.apply(m, op)
