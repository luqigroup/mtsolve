"""Finite-volume pieces of the 2-D node grid (Egbert and Kelbert, 2012)."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp


class _Grid:
    """Finite-volume pieces of a node grid with row heights ``hz`` and column widths ``hy``:
    ``G`` (edges x nodes), ``W_face`` (edges x cells; ``c = W_face @ coefficient``), ``W_mass``
    (nodes x cells, quarter areas), ``W_bottom`` (nodes x cells, half widths of bottom
    edges), ``width`` (dual width of a node in its row)."""

    def __init__(self, hy, hz):
        C, R = hy.size, hz.size
        nc = C + 1
        self.n_nodes, self.n_cells, self.nc, self.R = (R + 1) * nc, R * C, nc, R
        k, j = (a.ravel() for a in np.meshgrid(np.arange(R + 1), np.arange(C), indexing="ij"))
        ha, hlen = k * nc + j, hy[j]
        nh = ha.size
        rows, cols, vals = [], [], []
        for keep, kc in ((k >= 1, k - 1), (k < R, k)):
            e = np.flatnonzero(keep)
            rows.append(e)
            cols.append(kc[e] * C + j[e])
            vals.append(0.5 * hz[kc[e]] / hlen[e])
        k2, j2 = (a.ravel() for a in np.meshgrid(np.arange(R), np.arange(nc), indexing="ij"))
        va, vlen = k2 * nc + j2, hz[k2]
        for keep, jc in ((j2 >= 1, j2 - 1), (j2 < C, j2)):
            e = np.flatnonzero(keep)
            rows.append(nh + e)
            cols.append(k2[e] * C + jc[e])
            vals.append(0.5 * hy[jc[e]] / vlen[e])
        self.a = np.concatenate([ha, va])
        self.b = np.concatenate([ha + 1, va + nc])
        ne = self.a.size
        self.n_edges, self.n_h = ne, nh
        self.W_face = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows),
                                     np.concatenate(cols))), shape=(ne, self.n_cells))
        e = np.arange(ne)
        self.G = sp.csr_matrix((np.r_[-np.ones(ne), np.ones(ne)],
                                (np.r_[e, e], np.r_[self.a, self.b])), shape=(ne, self.n_nodes))
        kc, jc = (a.ravel() for a in np.meshgrid(np.arange(R), np.arange(C), indexing="ij"))
        cell = kc * C + jc
        corner = [kc * nc + jc, kc * nc + jc + 1, (kc + 1) * nc + jc, (kc + 1) * nc + jc + 1]
        q = np.tile(0.25 * hy[jc] * hz[kc], 4)
        self.W_mass = sp.csr_matrix((q, (np.concatenate(corner), np.tile(cell, 4))),
                                    shape=(self.n_nodes, self.n_cells))
        bc = (R - 1) * C + np.arange(C)
        bn = R * nc + np.arange(C)
        self.W_bottom = sp.csr_matrix((np.tile(0.5 * hy, 2), (np.r_[bn, bn + 1], np.r_[bc, bc])),
                                      shape=(self.n_nodes, self.n_cells))
        self.width = np.zeros(nc)
        self.width[:-1] += 0.5 * hy
        self.width[1:] += 0.5 * hy

    def assembler(self, free: np.ndarray):
        """Maps ``(c, M)`` to the data of ``A_FF`` in a fixed CSC pattern: returns
        ``(S_c, S_M, indices, indptr)`` with ``data = S_c @ c + S_M @ M``."""
        fidx = np.full(self.n_nodes, -1)
        fidx[free] = np.arange(free.size)
        a, b, e = fidx[self.a], fidx[self.b], np.arange(self.n_edges)
        r = np.r_[a, b, a, b]
        c = np.r_[a, b, b, a]
        sign = np.r_[np.ones(2 * e.size), -np.ones(2 * e.size)]
        par = np.r_[e, e, e, e]
        ok = (r >= 0) & (c >= 0)
        r, c, sign, par = r[ok], c[ok], sign[ok], par[ok]
        nf = free.size
        keys = np.r_[c * nf + r, np.arange(nf) * (nf + 1)]
        uniq, inv = np.unique(keys, return_inverse=True)
        ne = r.size
        S_c = sp.csr_matrix((sign, (inv[:ne], par)), shape=(uniq.size, self.n_edges))
        S_M = sp.csr_matrix((np.ones(nf), (inv[ne:], free)), shape=(uniq.size, self.n_nodes))
        indptr = np.searchsorted(uniq // nf, np.arange(nf + 1)).astype(np.int32)
        return S_c, S_M, (uniq % nf).astype(np.int32), indptr

