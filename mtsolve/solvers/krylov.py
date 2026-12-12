"""BiCGStab with a Jacobi preconditioner, in torch, for several right-hand sides at once.

For the 3-D systems too large to factor: one matrix (a torch sparse CSR tensor on any device),
the columns of the right-hand side iterated together, each stopped at its own relative
residual. The method is that of van der Vorst (1992, SIAM J. Sci. Stat. Comput.,
doi:10.1137/0913035); the GPU solver of Dong et al. (2024, Computers & Geosciences,
doi:10.1016/j.cageo.2024.105518) runs the same kind of iteration on the same systems.
"""

from __future__ import annotations

import numpy as np
import torch

from mtsolve.solvers import fused
from mtsolve.solvers.fused import Matrix


def _div(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.where(b != 0, a / torch.where(b != 0, b, 1), 0)


class BiCGStab:
    """``solve(rhs)`` for a fixed sparse ``A`` (scipy, complex), Jacobi-preconditioned.

    Args:
        A: The matrix (scipy sparse, square).
        device: Where the iteration runs.
        rtol: Relative residual at which a column stops.
        max_iter: Iterations at most; a column still above ``rtol`` then raises.
        correct: Optional map ``(x, b) -> x`` of the iterate (torch, ``(k, n)``) applied every
            ``every`` iterations, after which the iteration restarts from the corrected
            iterate (the 3-D operator's divergence correction).
        every: Iterations between corrections.
        check: Iterations between convergence checks.
    """

    def __init__(self, A, device="cuda", rtol: float = 1e-10, max_iter: int = 20000,
                 correct=None, every: int = 100, check: int = 10):
        self.device = torch.device(device)
        self.A = Matrix(A, self.device)
        self.w = torch.from_numpy(1.0 / A.diagonal().astype(np.complex128)).to(self.device)
        self.rtol, self.max_iter = float(rtol), int(max_iter)
        self.correct, self.every, self.check = correct, int(every), int(check)
        self.iterations = 0

    def solve(self, rhs, trans: str = "N") -> np.ndarray:
        """``A^-1 rhs`` for ``rhs`` ``(n,)`` or ``(n, k)``; ``trans`` is ignored (symmetric)."""
        rhs = np.asarray(rhs, np.complex128)
        one = rhs.ndim == 1
        b = torch.from_numpy(np.ascontiguousarray(np.atleast_2d(rhs.T))).to(self.device)
        A, w = self.A, self.w
        x = torch.zeros_like(b)
        tol = self.rtol * torch.linalg.vector_norm(b, dim=1).clamp_min(1e-300)
        it = 0
        span = self.every if self.correct is not None else self.max_iter
        while True:
            if self.correct is not None and it > 0:
                x = self.correct(x, b)
            r = b - A @ x
            done = torch.linalg.vector_norm(r, dim=1) <= tol
            if bool(done.all()):
                break
            r0, p, v = r.clone(), torch.zeros_like(b), torch.zeros_like(b)
            ones = torch.ones(b.shape[0], dtype=b.dtype, device=b.device)
            rho, alpha, omega = ones, ones, ones
            rho_new = fused.dots(r0, r)[0]
            for k in range(1, span + 1):
                if it >= self.max_iter:
                    raise RuntimeError(f"BiCGStab did not reach {self.rtol} in "
                                       f"{self.max_iter} iterations")
                beta = torch.where(done, 0, _div(rho_new, rho) * _div(alpha, omega))
                y = fused.direction(r, p, v, w, beta, omega)
                v = A @ y
                alpha = torch.where(done, 0, _div(rho_new, fused.dots(r0, v)[0]))
                s, z = fused.step(r, v, w, alpha)
                t = A @ z
                tt, ts = fused.dots(t, t, t, s)
                omega = torch.where(done, 0, _div(ts, tt))
                rr, rho_next = fused.update(x, r, y, z, s, t, r0, alpha, omega)
                rho, rho_new = rho_new, rho_next
                it += 1
                if k % self.check == 0 or k == span:
                    done = done | (rr.real.sqrt() <= tol)
                    if bool(done.all()):
                        break
            if bool(done.all()) and self.correct is None:
                break
        self.iterations = it
        out = x.T.cpu().numpy()
        return out[:, 0] if one else out
