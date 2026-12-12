"""GPU kernels of one BiCGStab iteration: the sparse product of several vectors with one pass
over the matrix, and the vector updates fused into four passes over memory.

Vectors are ``(k, n)`` complex (one row per right-hand side), scalars ``(k,)`` complex and the
Jacobi weights ``(n,)`` complex. On CUDA each function is one Triton kernel working on the
interleaved real and imaginary parts; elsewhere it is the same arithmetic in torch.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

BLOCK = 1024


def _fused(x: torch.Tensor) -> bool:
    return triton is not None and x.is_cuda


def _real(*xs):
    return [torch.view_as_real(x) for x in xs]


def _sums(partial: torch.Tensor) -> torch.Tensor:
    """``(k, blocks, 2 m)`` partial sums to ``m`` complex sums ``(m, k)``."""
    s = partial.sum(1)
    return torch.complex(s[:, 0::2], s[:, 1::2]).T


if triton is not None:
    @triton.jit
    def _cmul(ar, ai, br, bi):
        return ar * br - ai * bi, ar * bi + ai * br

    @triton.jit
    def _load(ptr, off, mask):
        return tl.load(ptr + 2 * off, mask=mask, other=0.0), \
            tl.load(ptr + 2 * off + 1, mask=mask, other=0.0)

    @triton.jit
    def _store(ptr, off, re, im, mask):
        tl.store(ptr + 2 * off, re, mask=mask)
        tl.store(ptr + 2 * off + 1, im, mask=mask)

    @triton.jit
    def _direction(r, p, v, w, y, beta, omega, n, BLOCK: tl.constexpr):
        j = tl.program_id(1)
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = i < n
        off = j * n + i
        br, bi = tl.load(beta + 2 * j), tl.load(beta + 2 * j + 1)
        orr, oi = tl.load(omega + 2 * j), tl.load(omega + 2 * j + 1)
        rr, ri = _load(r, off, mask)
        pr, pi = _load(p, off, mask)
        vr, vi = _load(v, off, mask)
        wr, wi = _load(w, i, mask)
        ovr, ovi = _cmul(orr, oi, vr, vi)
        tr, ti = _cmul(br, bi, pr - ovr, pi - ovi)
        pr, pi = rr + tr, ri + ti
        _store(p, off, pr, pi, mask)
        yr, yi = _cmul(wr, wi, pr, pi)
        _store(y, off, yr, yi, mask)

    @triton.jit
    def _step(r, v, w, s, z, alpha, n, BLOCK: tl.constexpr):
        j = tl.program_id(1)
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = i < n
        off = j * n + i
        ar, ai = tl.load(alpha + 2 * j), tl.load(alpha + 2 * j + 1)
        rr, ri = _load(r, off, mask)
        vr, vi = _load(v, off, mask)
        wr, wi = _load(w, i, mask)
        avr, avi = _cmul(ar, ai, vr, vi)
        sr, si = rr - avr, ri - avi
        _store(s, off, sr, si, mask)
        zr, zi = _cmul(wr, wi, sr, si)
        _store(z, off, zr, zi, mask)

    @triton.jit
    def _dots(a1, b1, a2, b2, out, n, nb, TWO: tl.constexpr, BLOCK: tl.constexpr):
        j = tl.program_id(1)
        blk = tl.program_id(0)
        i = blk * BLOCK + tl.arange(0, BLOCK)
        mask = i < n
        off = j * n + i
        ar, ai = _load(a1, off, mask)
        br, bi = _load(b1, off, mask)
        base = out + (j * nb + blk) * (4 if TWO else 2)
        tl.store(base, tl.sum(ar * br + ai * bi))
        tl.store(base + 1, tl.sum(ar * bi - ai * br))
        if TWO:
            ar, ai = _load(a2, off, mask)
            br, bi = _load(b2, off, mask)
            tl.store(base + 2, tl.sum(ar * br + ai * bi))
            tl.store(base + 3, tl.sum(ar * bi - ai * br))

    @triton.jit
    def _update(x, r, y, z, s, t, r0, alpha, omega, out, n, nb, BLOCK: tl.constexpr):
        j = tl.program_id(1)
        blk = tl.program_id(0)
        i = blk * BLOCK + tl.arange(0, BLOCK)
        mask = i < n
        off = j * n + i
        ar, ai = tl.load(alpha + 2 * j), tl.load(alpha + 2 * j + 1)
        orr, oi = tl.load(omega + 2 * j), tl.load(omega + 2 * j + 1)
        xr, xi = _load(x, off, mask)
        yr, yi = _load(y, off, mask)
        zr, zi = _load(z, off, mask)
        ayr, ayi = _cmul(ar, ai, yr, yi)
        ozr, ozi = _cmul(orr, oi, zr, zi)
        _store(x, off, xr + ayr + ozr, xi + ayi + ozi, mask)
        sr, si = _load(s, off, mask)
        tr, ti = _load(t, off, mask)
        otr, oti = _cmul(orr, oi, tr, ti)
        rr, ri = sr - otr, si - oti
        _store(r, off, rr, ri, mask)
        qr, qi = _load(r0, off, mask)
        base = out + (j * nb + blk) * 4
        tl.store(base, tl.sum(rr * rr + ri * ri))
        tl.store(base + 1, 0.0)
        tl.store(base + 2, tl.sum(qr * rr + qi * ri))
        tl.store(base + 3, tl.sum(qr * ri - qi * rr))


    @triton.jit
    def _ell(vals, cols, x, y, n, m, width, TWO: tl.constexpr, BLOCK: tl.constexpr):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = i < n
        a0r = tl.zeros([BLOCK], tl.float64)
        a0i = tl.zeros([BLOCK], tl.float64)
        a1r = tl.zeros([BLOCK], tl.float64)
        a1i = tl.zeros([BLOCK], tl.float64)
        for t in range(width):
            off = t * n + i
            vr, vi = _load(vals, off, mask)
            c = tl.load(cols + off, mask=mask, other=0)
            xr, xi = _load(x, c, mask)
            pr, pi = _cmul(vr, vi, xr, xi)
            a0r += pr
            a0i += pi
            if TWO:
                xr, xi = _load(x, m + c, mask)
                pr, pi = _cmul(vr, vi, xr, xi)
                a1r += pr
                a1i += pi
        _store(y, i, a0r, a0i, mask)
        if TWO:
            _store(y, n + i, a1r, a1i, mask)


class Matrix:
    """A sparse complex matrix for ``A @ X`` with rows ``X`` ``(k, n)``. On CUDA it is stored
    padded to its longest row (ELLPACK, entries of a row slot strided by ``n``), so that one
    pass over it serves two vectors with coalesced loads; elsewhere it is a torch CSR tensor."""

    def __init__(self, A, device):
        A = sp.csr_matrix(A)
        self.shape = A.shape
        device = torch.device(device)
        self.ell = triton is not None and device.type == "cuda"
        if not self.ell:
            self.A = torch.sparse_csr_tensor(
                torch.from_numpy(A.indptr.astype(np.int64)),
                torch.from_numpy(A.indices.astype(np.int64)),
                torch.from_numpy(A.data.astype(np.complex128)), size=A.shape).to(device)
            return
        counts = np.diff(A.indptr)
        self.width = int(counts.max(initial=0))
        rows = np.repeat(np.arange(A.shape[0]), counts)
        slot = np.arange(A.nnz) - np.repeat(A.indptr[:-1], counts)
        vals = np.zeros((self.width, A.shape[0]), np.complex128)
        cols = np.zeros((self.width, A.shape[0]), np.int32)
        vals[slot, rows], cols[slot, rows] = A.data, A.indices
        self.vals = torch.from_numpy(vals).to(device)
        self.cols = torch.from_numpy(cols).to(device)

    def __matmul__(self, X: torch.Tensor) -> torch.Tensor:
        if not self.ell:
            return torch.stack([self.A @ x for x in X])
        k, m = X.shape
        n = self.shape[0]
        Y = torch.empty(k, n, dtype=X.dtype, device=X.device)
        for j in range(0, k, 2):
            two = j + 1 < k
            x = X[j:j + 2].contiguous()
            y = Y[j:j + 2]
            _ell[(triton.cdiv(n, BLOCK),)](torch.view_as_real(self.vals), self.cols,
                                           torch.view_as_real(x), torch.view_as_real(y),
                                           n, m, self.width, TWO=two, BLOCK=BLOCK)
        return Y


def _grid(x):
    k, n = x.shape
    return (triton.cdiv(n, BLOCK), k), n, triton.cdiv(n, BLOCK)


def direction(r, p, v, w, beta, omega):
    """``p <- r + beta (p - omega v)`` in place; returns ``y = w p``."""
    if not _fused(r):
        p.copy_(r + beta[:, None] * (p - omega[:, None] * v))
        return w * p
    y = torch.empty_like(p)
    grid, n, _ = _grid(r)
    _direction[grid](*_real(r, p, v, w, y, beta, omega), n, BLOCK=BLOCK)
    return y


def step(r, v, w, alpha):
    """``s = r - alpha v`` and ``z = w s``."""
    if not _fused(r):
        s = r - alpha[:, None] * v
        return s, w * s
    s, z = torch.empty_like(r), torch.empty_like(r)
    grid, n, _ = _grid(r)
    _step[grid](*_real(r, v, w, s, z, alpha), n, BLOCK=BLOCK)
    return s, z


def dots(a1, b1, a2=None, b2=None) -> torch.Tensor:
    """Row-wise ``sum conj(a) b`` of one or two pairs, ``(m, k)``."""
    pairs = [(a1, b1)] + ([(a2, b2)] if a2 is not None else [])
    if not _fused(a1):
        return torch.stack([(a.conj() * b).sum(1) for a, b in pairs])
    grid, n, nb = _grid(a1)
    two = len(pairs) == 2
    out = torch.empty(a1.shape[0], nb, 4 if two else 2, dtype=torch.float64, device=a1.device)
    a2, b2 = (a2, b2) if two else (a1, b1)
    _dots[grid](*_real(a1, b1, a2, b2), out, n, nb, TWO=two, BLOCK=BLOCK)
    return _sums(out)


def update(x, r, y, z, s, t, r0, alpha, omega) -> torch.Tensor:
    """``x <- x + alpha y + omega z`` and ``r <- s - omega t`` in place; returns ``(|r|^2,
    <r0, r>)`` as ``(2, k)``."""
    if not _fused(x):
        x.add_(alpha[:, None] * y + omega[:, None] * z)
        r.copy_(s - omega[:, None] * t)
        return torch.stack([(r.abs() ** 2).sum(1).to(r.dtype), (r0.conj() * r).sum(1)])
    grid, n, nb = _grid(x)
    out = torch.empty(x.shape[0], nb, 4, dtype=torch.float64, device=x.device)
    _update[grid](*_real(x, r, y, z, s, t, r0, alpha, omega), out, n, nb, BLOCK=BLOCK)
    return _sums(out)
