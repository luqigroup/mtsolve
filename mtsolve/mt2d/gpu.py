"""The fused misfit and gradient of the 2-D problem with every step on the GPU.

:meth:`mtsolve.mt2d.operator.MT2D.misfit` with ``solver="cudss"`` runs here: per sample, mode and
frequency the coefficients, the assembly of ``A_FF`` into the planned cuDSS matrix, the
factorization, the forward solve, the station data and residual, the adjoint solve with the
same factors and the contraction to the gradient, all as torch operations on the GPU, so that
nothing but the model, the data and the gradient crosses to the host. The equations are those of
:mod:`mtsolve.mt2d.mode`, transcribed one for one (the CPU path is the reference in the tests).
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import torch

from mtsolve.layered import MU0
from mtsolve.mt2d.mode import _Mode
from mtsolve.solvers.cudss import _nvmath

C128 = torch.complex128


def _csr(A, device) -> torch.Tensor:
    A = sp.csr_matrix(A)
    A.sort_indices()
    return torch.sparse_csr_tensor(torch.from_numpy(A.indptr.astype(np.int64)),
                                   torch.from_numpy(A.indices.astype(np.int64)),
                                   torch.from_numpy(A.data.astype(np.complex128)),
                                   size=A.shape).to(device)


def _vec(x, device, dtype=C128) -> torch.Tensor:
    return torch.as_tensor(np.asarray(x), device=device).to(dtype)


class GpuMode:
    """One polarization (:class:`_Mode`) with its operators on the GPU and one planned cuDSS
    solver for its pattern."""

    def __init__(self, op: _Mode, device):
        dev = self.device = torch.device(device)
        self.te = op.mode == "te"
        g = op.g
        self.G, self.Gt = _csr(g.G, dev), _csr(g.G.T, dev)
        self.W_face, self.W_faceT = _csr(op.W_face, dev), _csr(op.W_face.T, dev)
        self.W_mass, self.W_massT = _csr(op.W_mass, dev), _csr(op.W_mass.T, dev)
        self.bottom = op.W_bottom is not None
        if self.bottom:
            self.W_bot, self.W_botT = _csr(op.W_bottom, dev), _csr(op.W_bottom.T, dev)
        self.S_c, self.S_M = _csr(op.S_c, dev), _csr(op.S_M, dev)
        self.I, self.It = _csr(op.I, dev), _csr(op.I.T, dev)
        if self.te:
            self.H, self.Ht = _csr(op.H_mat, dev), _csr(op.H_mat.T, dev)
            self.c_geom = _vec(op.c_geom, dev)
        else:
            self.q_geom = _vec(op.q_geom, dev)
        self.src, self.u_fixed = _vec(op.src, dev), _vec(op.u_fixed, dev)
        self.free = torch.as_tensor(op.free, device=dev)
        self.surf = torch.as_tensor(op.surf, device=dev)
        self.w = _vec(op.w, dev)
        self.sign = op.sign
        n = op.free.size
        adv = _nvmath()
        self.A = torch.sparse_csr_tensor(torch.from_numpy(op.indptr.astype(np.int32)),
                                         torch.from_numpy(op.indices.astype(np.int32)),
                                         torch.ones(op.indices.size, dtype=C128),
                                         size=(n, n)).to(dev)
        self.b = torch.zeros(n, dtype=C128, device=dev)
        self.solver = adv.DirectSolver(self.A, self.b)
        self.planned = False

    # --- the equations of _Mode, in torch ----------------------------------------------
    def coefficients(self, m, omega):
        iwm = 1j * omega * MU0
        if self.te:
            s = torch.exp(m)
            M = iwm * (self.W_mass @ s)
            if self.bottom:
                M = M + self.W_bot @ torch.sqrt(iwm * s)
            return self.c_geom, M, s
        r = torch.exp(-m)
        M = iwm * self.q_geom
        if self.bottom:
            M = M + self.W_bot @ torch.sqrt(iwm * r)
        return self.W_face @ r, M, r

    def apply(self, c, M, v):
        return self.Gt @ (c * (self.G @ v)) + M * v

    def contract(self, omega, s_or_r, q, u):
        iwm = 1j * omega * MU0
        qu = q * u
        if self.te:
            out = iwm * s_or_r * (self.W_massT @ qu)
            if self.bottom:
                out = out + 0.5 * torch.sqrt(iwm * s_or_r) * (self.W_botT @ qu)
            return out
        out = -s_or_r * (self.W_faceT @ ((self.G @ q) * (self.G @ u)))
        if self.bottom:
            out = out - 0.5 * torch.sqrt(iwm * s_or_r) * (self.W_botT @ qu)
        return out

    def _solve(self, rhs):
        self.b.copy_(rhs)
        return self.solver.solve()

    def misfit(self, m, omega, obs, sd, grad: bool):
        """``(value, grad or None, data (ns, 2))`` for one model ``m`` (torch, real, on the
        device) at one angular frequency; ``obs``, ``sd`` ``(ns, 2)`` torch."""
        iwm = 1j * omega * MU0
        mc = m.to(C128)
        c, M, sr = self.coefficients(mc, omega)
        self.A.values().copy_(self.S_c @ c + self.S_M @ M)
        if not self.planned:
            self.solver.plan()
            self.planned = True
        self.solver.factorize()
        rhs = iwm * self.src - self.apply(c, M, self.u_fixed)
        u = self.u_fixed.clone()
        u[self.free] = self._solve(rhs[self.free])
        if self.te:
            E, H = u[self.surf], (self.H @ u) / iwm
        else:
            E = -self.apply(c, M, u)[self.surf] / self.w
            H = torch.ones_like(E)
        Es, Hs = self.I @ E, self.I @ H
        Z = Es / Hs
        d = torch.stack([torch.log(Z.abs() ** 2 / (omega * MU0)),
                         torch.angle(self.sign * Z)], -1)
        res = (d - obs) / sd
        value = 0.5 * (res * res).sum()
        if not grad:
            return value, None, d
        wr = res / sd
        gc = (2 * wr[:, 0] - 1j * wr[:, 1]) / Z
        a, bb = self.It @ (gc / Hs), self.It @ (-gc * Z / Hs)
        r = torch.zeros_like(u)
        if self.te:
            p = (self.Ht @ bb) / iwm
            p[self.surf] = p[self.surf] + a
        else:
            r[self.surf] = -a / self.w
            p = self.apply(c, M, r)
        lam = torch.zeros_like(u)
        lam[self.free] = self._solve(p[self.free])        # A is symmetric
        return value, self.contract(omega, sr, r - lam, u).real, d

    def free_solver(self):
        self.solver.free()


def misfit_gpu(op, m, observed, sd, grad: bool = True):
    """The fused misfit of :meth:`MT2D.misfit` on the GPU: ``(values (B,), grads (B, n_cells)
    or None, data (B, *data_shape))`` as numpy arrays."""
    dev = torch.device(op.device)
    if op._gpu is None:
        op._gpu = {md: GpuMode(op._ops[md], dev) for md in op.modes}
    m_t = torch.as_tensor(np.asarray(m, float), device=dev)
    obs = torch.as_tensor(np.broadcast_to(np.asarray(observed, float), op.data_shape).copy(),
                          device=dev)
    sdv = torch.as_tensor(np.broadcast_to(np.asarray(sd, float), op.data_shape).copy(),
                          device=dev)
    B = m_t.shape[0]
    values = torch.zeros(B, dtype=torch.float64, device=dev)
    grads = torch.zeros_like(m_t) if grad else None
    data = torch.zeros((B,) + op.data_shape, dtype=torch.float64, device=dev)
    for b in range(B):
        for i, md in enumerate(op.modes):
            gm = op._gpu[md]
            for f in range(op.freqs.size):
                v, g, d = gm.misfit(m_t[b], op._omega(f), obs[i, f], sdv[i, f], grad)
                values[b] += v
                data[b, i, f] = d
                if grad:
                    grads[b] += g
    return (values.cpu().numpy(), grads.cpu().numpy() if grad else None, data.cpu().numpy())
