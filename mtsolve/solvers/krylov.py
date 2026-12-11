"""BiCGStab with a Jacobi preconditioner, in torch, for several right-hand sides at once.

For the 3-D systems too large to factor: one matrix (a torch sparse CSR tensor on any device),
the columns of the right-hand side iterated together, each stopped at its own relative
residual. The method is that of van der Vorst (1992, SIAM J. Sci. Stat. Comput.,
doi:10.1137/0913035); the GPU solver of Dong et al. (2024, Computers & Geosciences,
doi:10.1016/j.cageo.2024.105518) runs the same kind of iteration on the same systems.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import torch


def spmm(A: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """``A @ x`` for a sparse CSR ``A`` and ``x`` ``(n, k)``, one column at a time: torch's
    complex sparse-dense product with several columns is many times slower than its
    sparse-vector product."""
    return torch.stack([A @ x[:, j] for j in range(x.shape[1])], 1)


def _dot(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Column-wise ``sum conj(a) b``."""
    return (a.conj() * b).sum(0)


class BiCGStab:
    """``solve(rhs)`` for a fixed sparse ``A`` (scipy, complex), Jacobi-preconditioned.

    Args:
        A: The matrix (scipy sparse, square).
        device: Where the iteration runs.
        rtol: Relative residual at which a column stops.
        max_iter: Iterations at most; a column still above ``rtol`` then raises.
        correct: Optional map ``(x, b) -> x`` of the iterate ``(n, k)`` (torch tensors) applied every
            ``every`` iterations, after which the iteration restarts from the corrected
            iterate (the 3-D operator's divergence correction).
        every: Iterations between corrections.
    """

    def __init__(self, A, device="cuda", rtol: float = 1e-10, max_iter: int = 20000,
                 correct=None, every: int = 100):
        A = sp.csr_matrix(A)
        self.device = torch.device(device)
        self.A = torch.sparse_csr_tensor(torch.from_numpy(A.indptr.astype(np.int64)),
                                         torch.from_numpy(A.indices.astype(np.int64)),
                                         torch.from_numpy(A.data.astype(np.complex128)),
                                         size=A.shape).to(self.device)
        self.dinv = torch.from_numpy(1.0 / A.diagonal().astype(np.complex128)).to(self.device)
        self.rtol, self.max_iter = float(rtol), int(max_iter)
        self.correct, self.every = correct, int(every)
        self.iterations = 0

    def solve(self, rhs, trans: str = "N") -> np.ndarray:
        """``A^-1 rhs`` for ``rhs`` ``(n,)`` or ``(n, k)``; ``trans`` is ignored (symmetric)."""
        b = torch.from_numpy(np.asarray(rhs, np.complex128)).to(self.device)
        one = b.dim() == 1
        b = b[:, None] if one else b
        A, dinv = self.A, self.dinv[:, None]
        x = torch.zeros_like(b)
        nb = torch.linalg.vector_norm(b, dim=0)
        nb = torch.where(nb > 0, nb, torch.ones_like(nb))
        it = 0
        while True:
            if self.correct is not None and it > 0:
                x = self.correct(x, b)
            r = b - spmm(A, x)
            r0 = r.clone()
            rho = alpha = omega = torch.ones(b.shape[1], dtype=b.dtype, device=b.device)
            v = p = torch.zeros_like(b)
            done = torch.linalg.vector_norm(r, dim=0) <= self.rtol * nb
            if bool(done.all()):
                break
            for _ in range(self.every if self.correct is not None else self.max_iter):
                if it >= self.max_iter:
                    raise RuntimeError(f"BiCGStab did not reach {self.rtol} in "
                                       f"{self.max_iter} iterations")
                rho_new = _dot(r0, r)
                beta = (rho_new / rho) * (alpha / omega)
                p = r + beta * (p - omega * v)
                y = dinv * p
                v = spmm(A, y)
                alpha = rho_new / _dot(r0, v)
                s = r - alpha * v
                z = dinv * s
                t = spmm(A, z)
                tt = _dot(t, t)
                omega = torch.where(tt.abs() > 0, _dot(t, s) / tt, torch.zeros_like(tt))
                # finished columns stay as they are (their scalars may divide by zero now)
                x = torch.where(done, x, x + alpha * y + omega * z)
                r = torch.where(done, r, s - omega * t)
                rho = rho_new
                done = done | (torch.linalg.vector_norm(r, dim=0) <= self.rtol * nb)
                it += 1
                if bool(done.all()):
                    break
            if bool(done.all()) and self.correct is None:
                break
        self.iterations = it
        out = x.cpu().numpy()
        return out[:, 0] if one else out
