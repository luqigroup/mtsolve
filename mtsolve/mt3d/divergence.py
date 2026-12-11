"""Divergence correction of an iterate of the 3-D system, after Smith (1996, Geophysics,
doi:10.1190/1.1444009) as used in ModEM (Egbert and Kelbert, 2012).

The solution ``e`` of ``A e = b`` on the free edges satisfies ``i omega mu_0 G^T M_e(sigma) e =
G^T b`` at every node inside the boundary: ``C G = 0`` removes the curl-curl part, and what is
left is the discrete ``div(sigma E)`` balance (``G^T b = 0`` for the forward problem, whose
right-hand side comes from the boundary values; the adjoint's sources at the stations are not
divergence-free). Krylov iterates violate it in the air, where ``sigma`` is tiny and
the gradients of potentials are nearly in the null space of ``A``, so convergence stalls. The
correction removes the excess gradient part: ``(G^T M G) phi = G^T M e - G^T b / (i omega
mu_0)`` (``M = M_e(sigma)``, real, positive), then ``e <- e - G phi``. The Poisson system is
solved by conjugate gradients with a Jacobi preconditioner, on the iterate's device.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import torch

from mtsolve.layered import MU0
from mtsolve.solvers.krylov import spmm


def _csr(A, dtype, device) -> torch.Tensor:
    A = sp.csr_matrix(A)
    return torch.sparse_csr_tensor(torch.from_numpy(A.indptr.astype(np.int64)),
                                   torch.from_numpy(A.indices.astype(np.int64)),
                                   torch.from_numpy(A.data.astype(dtype)),
                                   size=A.shape).to(device)


class DivergenceCorrection:
    """``(x, b) -> x - G phi`` for iterates ``x`` ``(n_free, k)`` on the free edges of
    ``A x = b``.

    Args:
        G_free: The gradient from the inner nodes to the free edges (scipy sparse, real).
        mass: The edge masses ``M_e(sigma)`` on the free edges (real, positive).
        omega: The angular frequency.
        device: Where the correction runs.
        rtol, max_iter: Of the conjugate gradients.
    """

    def __init__(self, G_free, mass, omega: float, device="cuda", rtol: float = 1e-6,
                 max_iter: int = 2000):
        G_free = sp.csr_matrix(G_free)
        L = (G_free.T @ sp.diags(mass) @ G_free).tocsr()
        self.G = _csr(G_free, np.complex128, device)
        self.Gt = _csr(G_free.T.tocsr(), np.complex128, device)
        self.L = _csr(L, np.complex128, device)
        self.mass = torch.from_numpy(np.asarray(mass, np.complex128)).to(device)[:, None]
        self.dinv = torch.from_numpy(1.0 / L.diagonal().astype(np.complex128)).to(device)[:, None]
        self.rtol, self.max_iter = rtol, max_iter
        self.iwm = 1j * omega * MU0

    def __call__(self, x: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
        b = spmm(self.Gt, self.mass * x - rhs / self.iwm)
        phi = torch.zeros_like(b)
        r = b.clone()
        z = self.dinv * r
        p = z.clone()
        rz = (r.conj() * z).sum(0)
        nb = torch.linalg.vector_norm(b, dim=0).clamp_min(1e-300)
        for _ in range(self.max_iter):
            if bool((torch.linalg.vector_norm(r, dim=0) <= self.rtol * nb).all()):
                break
            q = spmm(self.L, p)
            a = rz / (p.conj() * q).sum(0)
            phi = phi + a * p
            r = r - a * q
            z = self.dinv * r
            rz_new = (r.conj() * z).sum(0)
            p = z + (rz_new / rz) * p
            rz = rz_new
        return x - spmm(self.G, phi)
