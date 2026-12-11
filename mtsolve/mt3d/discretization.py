"""The staggered-grid (Yee) finite-volume pieces of the 3-D problem on a tensor mesh.

The electric field lives on cell edges and the magnetic field on cell faces, as in Mackie et al.
(1994, Radio Science, doi:10.1029/94RS00326) and the ModEM code (Egbert and Kelbert, 2012,
Geophys. J. Int., doi:10.1111/j.1365-246X.2011.05347.x). Unknowns are ordered edges in ``x``,
then ``y``, then ``z``; faces likewise; within each block ``x`` is fastest, then ``y``, then
``z`` from the top of the air, so that every operator is a Kronecker product of 1-D ones.

- ``T``: the circulation of the edges around each face (entries +-1), right-handed in
  ``(x, y, z)`` with ``z`` down; ``C = diag(1 / area) T diag(length)`` is the curl, edges to
  faces, so ``H = -(i omega mu)^-1 C e`` on the faces.
- ``W_face`` (faces x cells): half of each cell's volume to each of its two faces normal to a
  direction; ``W_edge`` (edges x cells): a quarter of each cell's volume to each of its four
  edges along a direction. ``M_f = diag(W_face 1)`` and ``M_e(sigma) = diag(W_edge sigma)`` are
  the lumped mass matrices.
- ``G = diag(1 / length) T_g``: the gradient, nodes to edges, with ``T G = 0``; the gradient
  of a potential that vanishes on the boundary nodes lives on the free edges only.
- The system, multiplied through by ``mu_0``: ``A = C^T M_f C + i omega mu_0 M_e(sigma)``, complex
  symmetric; Dirichlet values on the edges tangential to the outer boundary.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from mtsolve.mt3d.mesh import TensorMesh3D


def _D(n: int) -> sp.csr_matrix:
    """Differences, ``n + 1`` nodes to ``n`` cells."""
    return sp.diags([-np.ones(n), np.ones(n)], [0, 1], shape=(n, n + 1), format="csr")


def _P(n: int) -> sp.csr_matrix:
    """Each of ``n`` cells to its two nodes, weight one."""
    return abs(_D(n)).T.tocsr()


def _I(n: int) -> sp.csr_matrix:
    return sp.identity(n, format="csr")


def _K(az, ay, ax) -> sp.csr_matrix:
    """The operator acting as ``az`` on ``z``, ``ay`` on ``y``, ``ax`` on ``x`` (``x`` fastest)."""
    return sp.kron(az, sp.kron(ay, ax)).tocsr()


def _lin(points: np.ndarray, q: np.ndarray) -> sp.csr_matrix:
    """Linear interpolation from values at ``points`` (increasing) to ``q`` (clipped inside)."""
    j = np.clip(np.searchsorted(points, q, side="right") - 1, 0, points.size - 2)
    t = np.clip((q - points[j]) / (points[j + 1] - points[j]), 0.0, 1.0)
    r = np.arange(q.size)
    return sp.csr_matrix((np.r_[1 - t, t], (np.r_[r, r], np.r_[j, j + 1])),
                         shape=(q.size, points.size))


class Grid3D:
    """Operators of :mod:`mtsolve.mt3d.discretization` for one mesh, and the station maps.

    Attributes:
        C: The curl (faces x edges).
        V_face: ``W_face 1``, the face volumes.
        W_edge: Edges x earth cells (the air's part is in ``mass_air``).
        mass_air: ``W_edge`` of the air cells times their conductivity ``sigma_air``.
        boundary, free: Edge indices on and inside the outer boundary.
        edge_z: Depth of each edge's center (m; negative in the air).
        edge_dir: 0, 1, 2 for edges along ``x``, ``y``, ``z``.
    """

    def __init__(self, mesh: TensorMesh3D, sigma_air: float = 1e-8):
        nx, ny, nzf, na = mesh.nx, mesh.ny, mesh.na + mesh.nz, mesh.na
        hx, hy, hz = mesh.hx, mesh.hy, mesh.hz_full
        self.mesh = mesh
        shapes_e = [(nzf + 1, ny + 1, nx), (nzf + 1, ny, nx + 1), (nzf, ny + 1, nx + 1)]
        shapes_f = [(nzf, ny, nx + 1), (nzf, ny + 1, nx), (nzf + 1, ny, nx)]
        self.shapes_e, self.shapes_f = shapes_e, shapes_f
        self.off_e = np.cumsum([0] + [int(np.prod(s)) for s in shapes_e])
        self.off_f = np.cumsum([0] + [int(np.prod(s)) for s in shapes_f])
        Dz, Dy, Dx = _D(nzf), _D(ny), _D(nx)
        Iz, Iy, Ix = _I(nzf), _I(ny), _I(nx)
        Iz1, Iy1, Ix1 = _I(nzf + 1), _I(ny + 1), _I(nx + 1)
        Z = lambda r, c: sp.csr_matrix((r, c))
        n_ex, n_ey, n_ez = (int(np.prod(s)) for s in shapes_e)
        n_fx, n_fy, n_fz = (int(np.prod(s)) for s in shapes_f)
        T = sp.bmat([
            [Z(n_fx, n_ex), -_K(Dz, Iy, Ix1), _K(Iz, Dy, Ix1)],
            [_K(Dz, Iy1, Ix), Z(n_fy, n_ey), -_K(Iz, Iy1, Dx)],
            [-_K(Iz1, Dy, Ix), _K(Iz1, Iy, Dx), Z(n_fz, n_ez)],
        ]).tocsr()
        g = lambda az, ay, ax, s: (az[:, None, None] * ay[None, :, None]
                                   * ax[None, None, :]).ravel()
        o = lambda n: np.ones(n)
        length = np.concatenate([g(o(nzf + 1), o(ny + 1), hx, None),
                                 g(o(nzf + 1), hy, o(nx + 1), None),
                                 g(hz, o(ny + 1), o(nx + 1), None)])
        area = np.concatenate([g(hz, hy, o(nx + 1), None), g(hz, o(ny + 1), hx, None),
                               g(o(nzf + 1), hy, hx, None)])
        self.C = (sp.diags(1.0 / area) @ T @ sp.diags(length)).tocsr()
        vol = g(hz, hy, hx, None)
        Pz, Py, Px = _P(nzf), _P(ny), _P(nx)
        W_face = sp.vstack([_K(Iz, Iy, Px), _K(Iz, Py, Ix), _K(Pz, Iy, Ix)]) @ sp.diags(vol / 2)
        W_edge = sp.vstack([_K(Pz, Py, Ix), _K(Pz, Iy, Px), _K(Iz, Py, Px)]) @ sp.diags(vol / 4)
        self.V_face = np.asarray(W_face.sum(1)).ravel()
        n_air = na * ny * nx
        W_edge = W_edge.tocsc()
        self.W_edge = W_edge[:, n_air:].tocsr()
        self.mass_air = sigma_air * np.asarray(W_edge[:, :n_air].sum(1)).ravel()
        # edges on the outer boundary (tangential to it)
        kk = [np.indices(s).reshape(3, -1) for s in shapes_e]
        on = [(k[0] == 0) | (k[0] == nzf) | (k[1] == 0) | (k[1] == ny) for k in kk[:1]]
        on.append((kk[1][0] == 0) | (kk[1][0] == nzf) | (kk[1][2] == 0) | (kk[1][2] == nx))
        on.append((kk[2][1] == 0) | (kk[2][1] == ny) | (kk[2][2] == 0) | (kk[2][2] == nx))
        on = np.concatenate(on)
        self.boundary, self.free = np.flatnonzero(on), np.flatnonzero(~on)
        zf = mesh.z_nodes_full
        zc = 0.5 * (zf[1:] + zf[:-1])
        self.edge_z = np.concatenate([np.repeat(zf, (ny + 1) * nx), np.repeat(zf, ny * (nx + 1)),
                                      np.repeat(zc, (ny + 1) * (nx + 1))])
        self.edge_dir = np.repeat([0, 1, 2], np.diff(self.off_e))
        self.n_edges, self.n_faces = int(self.off_e[-1]), int(self.off_f[-1])
        self.A_curl = (self.C.T @ sp.diags(self.V_face) @ self.C).tocsr()
        # the gradient, nodes to edges, and the nodes inside the outer boundary
        Tg = sp.vstack([_K(Iz1, Iy1, Dx), _K(Iz1, Dy, Ix1), _K(Dz, Iy1, Ix1)]).tocsr()
        self.G = (sp.diags(1.0 / length) @ Tg).tocsr()
        kn = np.indices((nzf + 1, ny + 1, nx + 1)).reshape(3, -1)
        inside = ((kn[0] > 0) & (kn[0] < nzf) & (kn[1] > 0) & (kn[1] < ny) & (kn[2] > 0)
                  & (kn[2] < nx))
        self.inner_nodes = np.flatnonzero(inside)

    def station_maps(self, stations: np.ndarray) -> tuple[sp.csr_matrix, sp.csr_matrix]:
        """``(Q_E, Q_F)`` for stations ``(ns, 2)`` of ``(x, y)`` on the surface: ``Q_E e``
        stacks ``E_x`` and ``E_y`` ``(2 ns,)`` by bilinear interpolation of the surface edges,
        ``Q_F f`` stacks ``H_x`` and ``H_y`` from the faces of the air row just above the
        surface (in the air ``H`` hardly changes with height: exactly not in 1-D)."""
        m = self.mesh
        nx, ny, na = m.nx, m.ny, m.na
        xs, ys = stations[:, 0], stations[:, 1]

        def bilinear(px, py, x, y):
            wx, wy = _lin(px, x).toarray(), _lin(py, y).toarray()
            return sp.csr_matrix((wy[:, :, None] * wx[:, None, :]).reshape(x.size, -1))

        ex = bilinear(m.x_centers, m.y_nodes, xs, ys)    # surface x-edges: (ny + 1, nx)
        ey = bilinear(m.x_nodes, m.y_centers, xs, ys)    # surface y-edges: (ny, nx + 1)
        fx = bilinear(m.x_nodes, m.y_centers, xs, ys)    # air x-faces of row na - 1
        fy = bilinear(m.x_centers, m.y_nodes, xs, ys)    # air y-faces of row na - 1
        ns = xs.size

        def place(block, offset, n_total):
            block = block.tocoo()
            return sp.csr_matrix((block.data, (block.row, block.col + offset)),
                                 shape=(ns, n_total))

        Q_E = sp.vstack([place(ex, self.off_e[0] + na * (ny + 1) * nx, self.n_edges),
                         place(ey, self.off_e[1] + na * ny * (nx + 1), self.n_edges)]).tocsr()
        Q_F = sp.vstack([place(fx, self.off_f[0] + (na - 1) * ny * (nx + 1), self.n_faces),
                         place(fy, self.off_f[1] + (na - 1) * (ny + 1) * nx, self.n_faces)])
        return Q_E, Q_F.tocsr()
