"""One polarization (TE or TM) of the 2-D problem: the operator, its derivative in ``m``,
and the forward, adjoint and linearized solves (equations in :mod:`mtsolve.mt2d.operator`)."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from mtsolve.layered import MU0
from mtsolve.mt2d.grid import _Grid
from mtsolve.mt2d.mesh import TensorMesh

_SPLU = dict(permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0,
             options=dict(SymmetricMode=True))


def _col(x):
    """``v -> v[:, None]`` when ``x`` holds several columns (2-D), else the identity: the
    per-node and per-cell vectors broadcast against one column or many."""
    return (lambda v: v[:, None]) if np.ndim(x) == 2 else (lambda v: v)


class _Mode:
    """One polarization on a mesh: geometry, boundary sets and data functionals, with
    nothing that depends on the frequency or the model."""

    def __init__(self, mode: str, mesh: TensorMesh, bottom: str, stations: np.ndarray):
        self.mode, self.bottom = mode, bottom
        te = mode == "te"
        if te and mesh.hz_air.size == 0:
            raise ValueError("the TE mode needs air cells (hz_air)")
        na = mesh.hz_air.size if te else 0
        g = _Grid(mesh.hy, np.concatenate([mesh.hz_air[::-1], mesh.hz]) if te else mesh.hz)
        self.g, nc = g, g.nc
        earth = na * mesh.ny + np.arange(mesh.n_cells)  # grid cells that carry m
        self.W_face = g.W_face[:, earth].tocsr()
        self.W_mass = g.W_mass[:, earth].tocsr()
        self.W_bottom = g.W_bottom[:, earth].tocsr() if bottom == "halfspace" else None
        self.surf = na * nc + np.arange(nc)
        self.w = g.width
        fixed = np.zeros(g.n_nodes, bool)
        self.u_fixed = np.zeros(g.n_nodes, complex)
        self.src = np.zeros(g.n_nodes)
        if te:
            self.c_geom = np.asarray(g.W_face.sum(1)).ravel()
            self.src[:nc] = g.width  # times i omega mu: H_y = 1 on the top of the air
            if bottom == "conductor":
                fixed[g.R * nc:] = True
            # -diag(1/w) A_air on the surface rows: the air half of the surface dual cells
            s, j = self.surf, np.arange(nc)
            hl = 0.5 * mesh.hz_air[0] / mesh.hy
            rows = [j, j, j[1:], j[1:], j[:-1], j[:-1]]
            cols = [s, s - nc, s[1:], s[:-1], s[:-1], s[1:]]
            v = [g.width / mesh.hz_air[0], -g.width / mesh.hz_air[0], hl, -hl, hl, -hl]
            A_air = sp.csr_matrix((np.concatenate(v), (np.concatenate(rows), np.concatenate(cols))),
                                  shape=(nc, g.n_nodes))
            self.H_mat = (-sp.diags(1.0 / g.width) @ A_air).tocsr()
        else:
            self.q_geom = np.asarray(g.W_mass.sum(1)).ravel()
            fixed[self.surf] = True
            self.u_fixed[self.surf] = 1.0
        self.free = np.flatnonzero(~fixed)
        self.S_c, self.S_M, self.indices, self.indptr = g.assembler(self.free)
        self.factorize = lambda A: splu(A, **_SPLU)  # MT2D(solver="cudss") replaces it
        g.W_face = g.W_mass = g.W_bottom = g.a = g.b = None  # kept per mode above, or unused
        y = mesh.y_nodes
        jj = np.clip(np.searchsorted(y, stations, side="right") - 1, 0, y.size - 2)
        t = (stations - y[jj]) / (y[jj + 1] - y[jj])
        ns = stations.size
        self.I = sp.csr_matrix((np.r_[1 - t, t], (np.r_[np.arange(ns), np.arange(ns)],
                                np.r_[jj, jj + 1])), shape=(ns, nc))
        self.sign = 1.0 if te else -1.0

    # --- the operator and its derivative in m -----------------------------------------
    def coefficients(self, m, omega):
        iwm = 1j * omega * MU0
        if self.mode == "te":
            s = np.exp(m)
            M = iwm * (self.W_mass @ s)
            if self.W_bottom is not None:
                M = M + self.W_bottom @ np.sqrt(iwm * s)
            return self.c_geom, M
        r = np.exp(-m)
        M = iwm * self.q_geom
        if self.W_bottom is not None:
            M = M + self.W_bottom @ np.sqrt(iwm * r)
        return self.W_face @ r, M

    def matrix(self, c, M):
        n = self.free.size
        data = self.S_c @ c + self.S_M @ M
        return sp.csc_matrix((data.astype(complex), self.indices, self.indptr), shape=(n, n))

    def apply(self, c, M, v):
        """``A v`` on all nodes, ``v`` one column or several."""
        g, col = self.g, _col(v)
        return g.G.T @ (col(c) * (g.G @ v)) + col(M) * v

    def d_apply(self, m, omega, dm, u):
        """``(dA/dm [dm]) u`` on all nodes; ``dm`` one column ``(n_cells,)`` or several."""
        iwm = 1j * omega * MU0
        col = _col(dm)
        if self.mode == "te":
            s = np.exp(m)
            out = iwm * (self.W_mass @ (col(s) * dm)) * col(u)
            if self.W_bottom is not None:
                out += (self.W_bottom @ (col(0.5 * np.sqrt(iwm * s)) * dm)) * col(u)
            return out
        r = np.exp(-m)
        G = self.g.G
        out = G.T @ ((self.W_face @ (col(-r) * dm)) * col(G @ u))
        if self.W_bottom is not None:
            out += (self.W_bottom @ (col(-0.5 * np.sqrt(iwm * r)) * dm)) * col(u)
        return out

    def contract(self, m, omega, q, u):
        """``d(q^T A(m) u)/dm``, the transpose of :meth:`d_apply` (bilinear, no conjugate);
        ``q`` one column ``(n_nodes,)`` or several."""
        iwm = 1j * omega * MU0
        col = _col(q)
        qu = q * col(u)
        if self.mode == "te":
            s = np.exp(m)
            out = col(iwm * s) * (self.W_mass.T @ qu)
            if self.W_bottom is not None:
                out += col(0.5 * np.sqrt(iwm * s)) * (self.W_bottom.T @ qu)
            return out
        r = np.exp(-m)
        G = self.g.G
        out = col(-r) * (self.W_face.T @ ((G @ q) * col(G @ u)))
        if self.W_bottom is not None:
            out -= col(0.5 * np.sqrt(iwm * r)) * (self.W_bottom.T @ qu)
        return out

    # --- forward, adjoint and linearized solves --------------------------------------
    def factor(self, m, omega):
        c, M = self.coefficients(m, omega)
        return c, M, self.factorize(self.matrix(c, M))

    def surface(self, c, M, u, omega):
        """``(E, H)`` on the surface nodes."""
        if self.mode == "te":
            return u[self.surf], (self.H_mat @ u) / (1j * omega * MU0)
        return -self.apply(c, M, u)[self.surf] / self.w, np.ones(self.surf.size, complex)

    def state(self, m, omega):
        """One factorization and forward solve: the coefficients ``c, M``, the factors ``lu``,
        the fields ``u`` and the station impedances ``Z`` and magnetic fields ``H``."""
        c, M, lu = self.factor(m, omega)
        u = self.u_fixed.copy()
        rhs = 1j * omega * MU0 * self.src - self.apply(c, M, self.u_fixed)
        u[self.free] = lu.solve(rhs[self.free])
        E, H = self.surface(c, M, u, omega)
        Es, Hs = self.I @ E, self.I @ H
        return dict(u=u, Z=Es / Hs, H=Hs, lu=lu, c=c, M=M)

    def solve(self, m, omega, keep: bool):
        st = self.state(m, omega)
        del st["c"], st["M"]
        if not keep:
            st["lu"] = None
        return st

    def sensitivity(self, m, omega, c, M, lu, u, Z, Hs, g):
        """``d(sum_k g_k Z_k)/dm``, complex, for station cotangents ``g`` (complex, ``(ns,)``
        or ``(ns, k)``), one transpose solve per column with the factors ``lu``. Its real
        part is the gradient of ``Re sum g Z``; with ``g = e_k / Z_k`` its real and imaginary
        parts are the gradients of ``log |Z_k|`` and ``arg Z_k``, both from one solve."""
        col = _col(g)
        a, b = self.I.T @ (g / col(Hs)), self.I.T @ (-g * col(Z / Hs))
        shape = (u.size,) + np.shape(g)[1:]
        r = np.zeros(shape, complex)
        if self.mode == "te":
            p = (self.H_mat.T @ b) / (1j * omega * MU0)
            p[self.surf] += a
        else:
            r[self.surf] = -a / col(self.w)
            p = self.apply(c, M, r)
        lam = np.zeros(shape, complex)
        lam[self.free] = lu.solve(np.ascontiguousarray(p[self.free]), trans="T")
        return self.contract(m, omega, r - lam, u)

    def vjp(self, m, omega, st, g):
        """``Re d(sum g Z)/dm`` for station cotangents ``g`` (complex)."""
        lu = st["lu"]
        if lu is None:
            c, M, lu = self.factor(m, omega)
        else:
            c, M = self.coefficients(m, omega)
        return self.sensitivity(m, omega, c, M, lu, st["u"], st["Z"], st["H"], g).real

    def linearized(self, m, omega, c, M, lu, u, Z, Hs, dm):
        """``dZ`` at the stations along ``dm`` (``(n_cells,)`` or ``(n_cells, k)``: one solve
        per column with the factors ``lu``)."""
        col = _col(dm)
        dAu = self.d_apply(m, omega, dm, u)
        du = np.zeros(dAu.shape, complex)
        du[self.free] = -lu.solve(np.ascontiguousarray(dAu[self.free]))
        if self.mode == "te":
            dE, dH = du[self.surf], (self.H_mat @ du) / (1j * omega * MU0)
        else:
            dE = -(dAu + self.apply(c, M, du))[self.surf] / col(self.w)
            dH = np.zeros(dE.shape, complex)
        return (self.I @ dE - col(Z) * (self.I @ dH)) / col(Hs)

    def jvp(self, m, omega, st, dm):
        """``dZ`` at the stations along ``dm``."""
        lu = st["lu"]
        if lu is None:
            c, M, lu = self.factor(m, omega)
        else:
            c, M = self.coefficients(m, omega)
        return self.linearized(m, omega, c, M, lu, st["u"], st["Z"], st["H"], dm)


