"""3-D magnetotelluric forward map with a hand-written adjoint, as a torch layer.

**Equations.** Time dependence ``exp(+i omega t)``, ``mu = mu_0``, ``z`` down. The electric field
``e`` on the edges of the staggered grid (:mod:`mtsolve.mt3d.discretization`) solves
``(C^T M_f C + i omega mu_0 M_e(sigma)) e = 0`` inside the domain, with ``sigma = exp(m)`` in the
earth and ``sigma_air`` in the air, and Dirichlet values on the edges tangential to the outer
boundary. The boundary values are the plane-wave fields of a fixed layered model
(``boundary_sigma``, one value per earth row, :func:`mtsolve.layered.layered_field`): ``E_x``
under ``H_y = 1`` for the first source polarization and ``E_y`` under ``H_x = -1`` for the
second. They do not depend on ``m``, so the padding must reach far enough that the model is
layered near the boundary.

**Data.** At each station the horizontal fields of both polarizations form ``2 x 2`` matrices
``E`` (rows ``E_x, E_y``) and ``H`` (rows ``H_x, H_y``), and ``Z = E H^-1``: ``(Z_xx, Z_xy, Z_yx,
Z_yy)``, returned as real and imaginary parts, ``(B, n_freq, n_stations, 4, 2)``. ``E`` comes
from the surface edges and ``H = -(i omega mu_0)^-1 C e`` from the faces of the air row above the
surface, both interpolated bilinearly to the station.

**Gradient.** For ``dL = Re sum G * dZ`` (``G`` ``2 x 2`` per station), ``dZ = (dE - Z dH)
H^-1`` gives the cotangents ``W = G H^-T`` on ``E`` and ``-Z^T W`` on ``H``; with ``p`` their pull
back to the edges and ``A_FF lambda = p_F`` (``A`` is complex symmetric, so the adjoint solve is a
plain solve), ``dL/dm = -Re(i omega mu_0 sigma * W_edge^T sum_pol(lambda * e))``.

**Solvers.** ``"superlu"`` (CPU, sparse direct), ``"cudss"`` (GPU, sparse direct,
:mod:`mtsolve.solvers.cudss`) for grids small enough to factor; ``"bicgstab"`` (any device,
:mod:`mtsolve.solvers.krylov`, Jacobi-preconditioned, with the divergence correction of
:mod:`mtsolve.mt3d.divergence` every ``every`` iterations) for larger ones. The factors are not kept between the forward and
the backward pass: the backward pass factors (or iterates) again.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import torch
from scipy.sparse.linalg import splu
from torch.autograd.function import once_differentiable

from mtsolve.layered import MU0, layered_field
from mtsolve.mt3d.discretization import Grid3D
from mtsolve.mt3d.mesh import TensorMesh3D

SOLVERS = ("superlu", "cudss", "bicgstab")
_SPLU = dict(permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0,
             options=dict(SymmetricMode=True))


class MT3D:
    """The forward map ``m`` (``(B, n_cells)`` or ``(n_cells,)``, float64, ``log sigma`` of the
    earth cells in the order of :class:`TensorMesh3D`) to the impedances at the stations.

    Args:
        mesh: The :class:`TensorMesh3D`.
        frequencies: Frequencies (Hz).
        stations: ``(n_stations, 2)``: ``(x, y)`` on the surface, inside the mesh.
        boundary_sigma: ``(nz,)`` conductivity (S/m) per earth row of the layered model that
            gives the boundary values.
        solver: One of :data:`SOLVERS`.
        sigma_air: Conductivity of the air (S/m).
        device: The device of ``"cudss"`` and ``"bicgstab"``.
        rtol, max_iter: Relative residual and iterations at most of ``"bicgstab"``.
        every: Iterations of ``"bicgstab"`` between divergence corrections
            (:mod:`mtsolve.mt3d.divergence`).
    """

    def __init__(self, mesh: TensorMesh3D, frequencies, stations, boundary_sigma,
                 solver: str = "superlu", sigma_air: float = 1e-8, device: str = "cuda",
                 rtol: float = 1e-10, max_iter: int = 20000, every: int = 100):
        if solver not in SOLVERS:
            raise ValueError(f"solver in {SOLVERS}; got {solver!r}")
        self.freqs = np.atleast_1d(np.asarray(frequencies, float))
        self.stations = np.atleast_2d(np.asarray(stations, float))
        bs = np.asarray(boundary_sigma, float)
        if not np.all(self.freqs > 0) or self.stations.shape[1] != 2:
            raise ValueError("frequencies must be positive and stations (n, 2)")
        if bs.shape != (mesh.nz,) or not np.all(bs > 0):
            raise ValueError(f"boundary_sigma must be ({mesh.nz},) positive; got {bs.shape}")
        x, y = self.stations.T
        if (x.min() < mesh.x_nodes[0] or x.max() > mesh.x_nodes[-1] or y.min() < mesh.y_nodes[0]
                or y.max() > mesh.y_nodes[-1]):
            raise ValueError("every station must lie on the mesh's surface")
        self.mesh, self.solver, self.device, self.rtol = mesh, solver, device, rtol
        self.max_iter, self.every = max_iter, every
        self.g = g = Grid3D(mesh, sigma_air)
        self.Q_E, Q_F = g.station_maps(self.stations)
        self.Q_FC = (Q_F @ g.C).tocsr()                  # (2 ns, edges): H times -(i w mu)
        F, B = g.free, g.boundary
        A = g.A_curl
        self.A_FF = A[F][:, F].tocsr()
        self.A_FF.sort_indices()
        self.A_FB = A[F][:, B].tocsr()
        self._diag = self._diag_positions()
        self._eB = [self._boundary_values(f, bs) for f in self.freqs]
        self._cudss = self._G_free = None
        self.data_shape = (self.freqs.size, self.stations.shape[0], 4, 2)

    def __call__(self, m: torch.Tensor) -> torch.Tensor:
        squeeze = m.dim() == 1
        out = _MT3DFunction.apply(m.unsqueeze(0) if squeeze else m, self)
        return out[0] if squeeze else out

    # --- pieces -------------------------------------------------------------------------
    def _diag_positions(self) -> np.ndarray:
        A = self.A_FF
        rows = np.repeat(np.arange(A.shape[0]), np.diff(A.indptr))
        pos = np.flatnonzero(rows == A.indices)
        if pos.size != A.shape[0]:
            raise RuntimeError("the curl-curl pattern misses a diagonal entry")
        return pos

    def _boundary_values(self, f, bs) -> np.ndarray:
        """``(n_boundary, 2)``: the layered fields on the boundary edges, both polarizations."""
        g = self.g
        B = g.boundary
        E = layered_field(bs, self.mesh.hz[:-1], f, g.edge_z[B])
        out = np.zeros((B.size, 2), complex)
        out[g.edge_dir[B] == 0, 0] = E[g.edge_dir[B] == 0]
        out[g.edge_dir[B] == 1, 1] = E[g.edge_dir[B] == 1]
        return out

    def _check(self, m):
        m = np.asarray(m, float)
        if m.ndim != 2 or m.shape[1] != self.mesh.n_cells or not np.isfinite(m).all():
            raise ValueError(f"m must be finite with shape (B, {self.mesh.n_cells}); got "
                             f"{m.shape}")
        return m

    def _omega(self, f):
        return 2 * np.pi * self.freqs[f]

    def matrix(self, m, omega) -> sp.csr_matrix:
        """``A_FF`` at one model ``m`` ``(n_cells,)`` and angular frequency."""
        g = self.g
        mass = 1j * omega * MU0 * (g.W_edge @ np.exp(m) + g.mass_air)
        A = self.A_FF.astype(complex)
        A.data[self._diag] += mass[g.free]
        return A

    def _factor(self, A, m, omega):
        if self.solver == "superlu":
            return splu(A.tocsc(), **_SPLU)
        if self.solver == "cudss":
            if self._cudss is None:
                from mtsolve.solvers.cudss import CudssFactorizer
                self._cudss = CudssFactorizer(A.indptr, A.indices, self.device)
            return self._cudss(A)
        from mtsolve.mt3d.divergence import DivergenceCorrection
        from mtsolve.solvers.krylov import BiCGStab
        g = self.g
        if self._G_free is None:
            self._G_free = g.G[g.free][:, g.inner_nodes].tocsr()
        mass = (g.W_edge @ np.exp(m) + g.mass_air)[g.free]
        fix = DivergenceCorrection(self._G_free, mass, omega, self.device)
        return BiCGStab(A, self.device, self.rtol, max_iter=self.max_iter, correct=fix,
                        every=self.every)

    def _fields(self, e, omega):
        """Station ``E``, ``H`` ``(ns, 2, 2)`` (rows ``x, y``; columns the polarizations)."""
        ns = self.stations.shape[0]
        E = (self.Q_E @ e).reshape(2, ns, 2).transpose(1, 0, 2)
        H = (-(self.Q_FC @ e) / (1j * omega * MU0)).reshape(2, ns, 2).transpose(1, 0, 2)
        return E, H

    def state(self, m, f) -> dict:
        """One solve of both polarizations: the edge fields ``e`` ``(n_edges, 2)``, the factors,
        and the station ``E``, ``H``, ``Z``."""
        g, omega = self.g, self._omega(f)
        A = self.matrix(m, omega)
        fac = self._factor(A, m, omega)
        e = np.zeros((g.n_edges, 2), complex)
        eB = self._eB[f]
        e[g.boundary] = eB
        e[g.free] = fac.solve(-(self.A_FB @ eB))
        E, H = self._fields(e, omega)
        return dict(e=e, E=E, H=H, Z=E @ np.linalg.inv(H), fac=fac)

    # --- forward, adjoint, linearized ---------------------------------------------------
    def impedance(self, m) -> np.ndarray:
        """Complex ``Z`` ``(B, n_freq, n_stations, 2, 2)``."""
        m = self._check(np.atleast_2d(m))
        return np.stack([np.stack([self.state(mb, f)["Z"] for f in range(self.freqs.size)])
                         for mb in m])

    @staticmethod
    def _to_data(Z) -> np.ndarray:
        Z = Z.reshape(Z.shape[:-2] + (4,))
        return np.stack([Z.real, Z.imag], -1)

    def solve(self, m) -> dict:
        """Per (sample, frequency) the fields and station impedances (factors dropped)."""
        m = self._check(m)
        out = {}
        for b in range(m.shape[0]):
            for f in range(self.freqs.size):
                st = self.state(m[b], f)
                st.pop("fac")
                out[(b, f)] = st
        return out

    def data(self, m, states) -> np.ndarray:
        B = np.asarray(m).shape[0]
        Z = np.zeros((B, self.freqs.size, self.stations.shape[0], 2, 2), complex)
        for (b, f), st in states.items():
            Z[b, f] = st["Z"]
        return self._to_data(Z)

    def _vjp_one(self, m, f, st, v):
        g, omega = self.g, self._omega(f)
        G = (v[..., 0] - 1j * v[..., 1]).reshape(-1, 2, 2)
        W = G @ np.linalg.inv(st["H"]).transpose(0, 2, 1)
        cH = -st["Z"].transpose(0, 2, 1) @ W
        ns = G.shape[0]
        stack = lambda c: c.transpose(1, 0, 2).reshape(2 * ns, 2)
        p = self.Q_E.T @ stack(W) - (self.Q_FC.T @ stack(cH)) / (1j * omega * MU0)
        fac = st.get("fac") or self._factor(self.matrix(m, omega), m, omega)
        lam = np.zeros((g.n_edges, 2), complex)
        lam[g.free] = fac.solve(np.ascontiguousarray(p[g.free]))
        q = (lam * st["e"]).sum(1)
        return -(1j * omega * MU0 * np.exp(m) * (g.W_edge.T @ q)).real

    def vjp(self, m, states, v) -> np.ndarray:
        """``J^T v`` ``(B, n_cells)`` for ``v`` of the data's shape, by adjoint solves."""
        m = self._check(m)
        v = np.asarray(v, float).reshape((m.shape[0],) + self.data_shape)
        out = np.zeros(m.shape)
        for (b, f), st in states.items():
            out[b] += self._vjp_one(m[b], f, st, v[b, f])
        return out

    def jvp(self, m, dm) -> np.ndarray:
        """``J dm`` of the data's shape, by linearized solves."""
        m, dm = self._check(m), np.asarray(dm, float).reshape(np.shape(m))
        g = self.g
        out = np.zeros((m.shape[0],) + self.data_shape)
        for b in range(m.shape[0]):
            for f in range(self.freqs.size):
                omega = self._omega(f)
                st = self.state(m[b], f)
                dAe = (1j * omega * MU0 * (g.W_edge @ (np.exp(m[b]) * dm[b])))[:, None] * st["e"]
                de = np.zeros_like(st["e"])
                de[g.free] = -st["fac"].solve(np.ascontiguousarray(dAe[g.free]))
                dE, dH = self._fields(de, omega)
                dZ = (dE - st["Z"] @ dH) @ np.linalg.inv(st["H"])
                out[b, f] = self._to_data(dZ)
        return out


class _MT3DFunction(torch.autograd.Function):
    """``m`` ``(B, n_cells)`` to data; the backward pass is :meth:`MT3D.vjp` (factors again).
    Differentiable once."""

    @staticmethod
    def forward(ctx, m, op):
        if m.dtype != torch.float64:
            raise ValueError(f"m must be float64; got {m.dtype}")
        mn = m.detach().cpu().numpy().copy()
        states = op.solve(mn)
        ctx.op, ctx.m, ctx.device = op, mn, m.device
        ctx.states = states if ctx.needs_input_grad[0] else None
        return torch.from_numpy(op.data(mn, states)).to(m.device)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        g = ctx.op.vjp(ctx.m, ctx.states, grad.detach().cpu().numpy())
        ctx.states = ctx.m = None
        return torch.from_numpy(g).to(ctx.device), None
