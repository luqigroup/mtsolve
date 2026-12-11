"""Sparse direct solves on the GPU with NVIDIA cuDSS (through ``nvmath-python``).

The 2-D and 3-D matrices are complex symmetric and keep one sparsity pattern across periods and
models, so a :class:`CudssFactorizer` plans (reorders and analyzes) once per thread and every
later factorization copies new values into the planned matrix on the GPU and factors again. As
the matrix is symmetric, the arrays of its CSC form are those of its CSR form, and the transpose
solve of an adjoint is the plain solve.

A factorization lives in its thread's planned solver until that thread's next factorization, so
its handle (:class:`GpuFactor`) refuses to solve after that; the operators factor again in the
backward pass.

**Install**: ``pip install -e .[gpu]``. When torch's CUDA libraries must stay as they are, install
the GPU packages into a separate folder instead::

    pip install --no-deps --target ~/mtsolve_gpulibs nvmath-python==1.1.0 \\
        nvidia-cudss-cu12==1.0.0.35 "cuda-bindings>=12.9.2,<13" "cuda-core>=0.5,<2" \\
        "cuda-pathfinder>=1.8.4,<2"

and set ``MTSOLVE_GPULIBS`` to that folder: it is added to ``sys.path`` and ``libcudss.so.1`` is
loaded from it before ``nvmath`` is imported.
"""

from __future__ import annotations

import ctypes
import os
import sys
import threading

import numpy as np
import torch

_LOCK = threading.Lock()
_NVMATH = None


def _nvmath():
    """Import ``nvmath.sparse.advanced`` once (from ``MTSOLVE_GPULIBS`` if set)."""
    global _NVMATH
    with _LOCK:
        if _NVMATH is None:
            root = os.path.expanduser(os.environ.get("MTSOLVE_GPULIBS", ""))
            if root and os.path.isdir(root):
                if root not in sys.path:
                    sys.path.insert(0, root)
                lib = os.path.join(root, "nvidia", "cu12", "lib", "libcudss.so.1")
                if os.path.exists(lib):
                    ctypes.CDLL(lib, mode=ctypes.RTLD_GLOBAL)
            try:
                from nvmath.sparse import advanced
            except ImportError as err:
                raise ImportError("solver='cudss' needs nvmath-python and cuDSS; see the "
                                  "install note in mtsolve/solvers/cudss.py") from err
            _NVMATH = advanced
    return _NVMATH


class _Planned:
    """One pattern's planned cuDSS solver on one thread: the matrix (values overwritten per
    factorization) and one right-hand side column on the GPU."""

    def __init__(self, indptr, indices, data, device):
        adv = _nvmath()
        n = indptr.size - 1
        self.device = device
        self.A = torch.sparse_csr_tensor(torch.from_numpy(np.asarray(indptr, np.int32)),
                                         torch.from_numpy(np.asarray(indices, np.int32)),
                                         torch.from_numpy(np.asarray(data, np.complex128)),
                                         size=(n, n)).to(device)
        self.b = torch.zeros(n, dtype=torch.complex128, device=device)
        self.solver = adv.DirectSolver(self.A, self.b)
        self.solver.plan()
        self.version = 0

    def factor(self, data) -> int:
        self.A.values().copy_(torch.from_numpy(np.asarray(data, np.complex128)))
        self.solver.factorize()
        self.version += 1
        return self.version

    def solve(self, rhs: np.ndarray) -> np.ndarray:
        self.b.copy_(torch.from_numpy(np.ascontiguousarray(rhs, np.complex128)))
        return self.solver.solve().cpu().numpy()


class GpuFactor:
    """A factorization held by a :class:`_Planned` solver; ``solve`` takes one column ``(n,)``
    or several ``(n, k)`` (one solve each) and ``trans`` is ignored (``A`` is symmetric)."""

    def __init__(self, planned: _Planned, version: int, nnz: int):
        self._p, self._v, self.nnz = planned, version, nnz

    def solve(self, rhs, trans: str = "N") -> np.ndarray:
        if self._p.version != self._v:
            raise RuntimeError("this GPU factorization was overwritten by a later one on the "
                               "same thread; factor again")
        rhs = np.asarray(rhs)
        if rhs.ndim == 1:
            return self._p.solve(rhs)
        return np.stack([self._p.solve(rhs[:, j]) for j in range(rhs.shape[1])], 1)


class CudssFactorizer:
    """``factorize(A) -> GpuFactor`` for one symmetric pattern (``indptr``, ``indices``), one
    planned solver per thread (each holds one factorization at a time)."""

    def __init__(self, indptr, indices, device="cuda"):
        self.indptr, self.indices = np.asarray(indptr), np.asarray(indices)
        self.device = torch.device(device)
        self._local = threading.local()

    def __call__(self, A) -> GpuFactor:
        if not (np.array_equal(A.indptr, self.indptr) and np.array_equal(A.indices, self.indices)):
            raise ValueError("the matrix's pattern differs from the planned one")
        p = getattr(self._local, "planned", None)
        if p is None:
            p = self._local.planned = _Planned(self.indptr, self.indices, A.data, self.device)
        return GpuFactor(p, p.factor(A.data), int(A.nnz))
