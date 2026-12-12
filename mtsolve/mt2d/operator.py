"""2-D magnetotelluric forward map with a hand-written adjoint, as a torch layer.

The finite-difference (node-based finite-volume) discretization of Egbert and
Kelbert (2012, Geophys. J. Int., doi:10.1111/j.1365-246X.2011.05347.x) on a
tensor mesh, with the unknown ``m = log sigma`` (S/m) per earth cell.

**Conventions.** Time dependence ``exp(+i omega t)``, quasi-static fields,
``mu = mu_0`` everywhere; ``x`` is the strike, ``y`` across strike, ``z``
positive down with the surface at ``z = 0``. Maxwell's equations are
``curl E = -i omega mu H`` and ``curl H = sigma E``. Impedances are
``Z_xy = E_x / H_y`` (TE) and ``Z_yx = E_y / H_x`` (TM), in ohms; over a
half-space ``Z_xy = -Z_yx = sqrt(i omega mu / sigma)``. Apparent resistivity
``rho_a = |Z|^2 / (omega mu)`` and phase ``arg Z_xy`` (TE), ``arg(-Z_yx)``
(TM), both 45 degrees over a half-space; the layer returns ``log rho_a``
(natural log, ohm m) and the phase in radians, or ``(Re Z, Im Z)``.

**Equations as discretized.** TE: ``-div grad E_x + i omega mu sigma E_x = 0``
in the earth and an air layer (``sigma = 0``), ``H_y = -(i omega mu)^-1 dE_x/dz``.
TM: ``-div(rho grad H_x) + i omega mu H_x = 0`` in the earth only, ``rho = 1 /
sigma``, ``E_y = rho dH_x/dz``. Both are ``A u = b`` with the field ``u`` on
the mesh nodes and ``A = G^T diag(c) G + diag(M)``: ``G`` the node-to-edge
difference, ``c_e`` the flux coefficient of edge ``e`` (length of its dual face
over its length; TM: weighted by the length-weighted mean of ``rho`` of the two
cells the dual face crosses), ``M_n`` the mass of node ``n`` (TE: ``i omega mu``
times the area-weighted ``sigma`` of the dual cell; TM: ``i omega mu`` times
the dual area). ``A`` is complex symmetric with positive semidefinite real and
imaginary parts, so the LU factors are taken without pivoting (SuperLU,
symmetric mode) and the adjoint solve is the transpose solve with them.

**Boundaries.** Top of the air (TE): uniform ``H_y = 1``, a Neumann condition
that puts ``b`` on the top nodes. Surface (TM): ``H_x = 1``, Dirichlet. Sides:
zero lateral derivative, which is the 1-D solution of the side column when the
model there is 1-D. Bottom: the impedance of a half-space of each bottom cell's
conductivity (``dE/dz = -k E``, ``k = sqrt(i omega mu sigma)``), exact for a 1-D
model; or a perfect conductor (``bottom="conductor"``: ``E_x = 0`` for TE,
``dH_x/dz = 0`` for TM). These differ from fixed 1-D boundary values: they keep
``A`` symmetric and ``b`` free of ``m`` (TE), and their error is set by the
padding.

**Data.** At surface node ``j`` with dual width ``w_j``: TE ``E_x = u_j`` and
``H_y = -(A_air u)_j / (i omega mu w_j)``, ``A_air`` the part of ``A`` from the
air half of the dual cell (the flux balance of the earth half gives the same
number, since the row of ``A`` vanishes); TM ``H_x = 1`` and ``E_y = -(A u)_j
/ w_j``, the flux through the surface from the balance of the half dual cell
below it, which depends on ``rho`` of the first row. Both are second-order in a
1-D model. Fields are interpolated linearly to the stations, then ``Z = E/H``.

**Gradient.** For a real loss ``L`` with ``dL = Re sum_k g_k dZ_k`` and ``dZ =
(dE - Z dH) / H``, ``dL = Re(p^T du + r^T dA u)``; with ``A_FF^T lambda = p_F``
on the free nodes, ``dL/dm = Re contract(r - lambda, u)``, where
``contract(q, u) = d(q^T A(m) u)/dm`` (``r`` is TM's measurement term). One
factorization a frequency and mode serves the forward and the adjoint solve;
``keep_factors=False`` drops it after the forward and factorizes again in the
backward pass, so memory holds only the fields. ``J v`` is the linearized
forward, ``du_F = -A_FF^-1 (dA[v] u)_F``.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from mtsolve.layer import apply
from mtsolve.layered import MU0
from mtsolve.mt2d.mesh import TensorMesh
from mtsolve.mt2d.mode import _Mode

MODES = ("te", "tm")
OUTPUTS = ("logrho_phase", "impedance")
BOTTOMS = ("halfspace", "conductor")
SOLVERS = ("superlu", "cudss")


class MT2D:
    """The forward map ``m`` (``(B, n_cells)`` or ``(n_cells,)``, float64) to data
    ``(B, n_modes, n_freq, n_stations, 2)``: ``(log rho_a, phase)`` or ``(Re Z, Im Z)``.

    Calling it is a torch layer whose backward pass is the adjoint. ``keep_factors=False`` keeps only the fields between the passes and factorizes again
    in the backward pass. ``workers`` threads share the (sample, mode, frequency) solves
    (default ``OMP_NUM_THREADS``, else 1); SuperLU releases the GIL while it factors.

    Args:
        mesh: The :class:`TensorMesh`.
        frequencies: Frequencies (Hz).
        stations: ``y`` of the surface stations (m), inside the mesh.
        modes: A subset of ``("te", "tm")``, in that order.
        output: ``"logrho_phase"`` or ``"impedance"``.
        bottom: ``"halfspace"`` or ``"conductor"`` (module docstring).
        solver: ``"superlu"`` (CPU) or ``"cudss"`` (GPU, :mod:`mtsolve.solvers.cudss`; the
            factors are not kept between the passes, whatever ``keep_factors`` says).
        device: The GPU of ``solver="cudss"``.
    """

    def __init__(self, mesh: TensorMesh, frequencies, stations, modes=MODES,
                 output: str = "logrho_phase", bottom: str = "halfspace",
                 keep_factors: bool = True, workers: int | None = None,
                 solver: str = "superlu", device: str = "cuda"):
        modes = tuple(modes)
        if solver not in SOLVERS:
            raise ValueError(f"solver in {SOLVERS}; got {solver!r}")
        if not modes or any(md not in MODES for md in modes) or len(set(modes)) < len(modes):
            raise ValueError(f"modes must be a nonempty subset of {MODES}; got {modes!r}")
        if output not in OUTPUTS or bottom not in BOTTOMS:
            raise ValueError(f"output in {OUTPUTS}, bottom in {BOTTOMS}; got {output!r}, {bottom!r}")
        self.freqs = np.atleast_1d(np.asarray(frequencies, float))
        self.stations = np.atleast_1d(np.asarray(stations, float))
        if not (np.all(self.freqs > 0) and self.stations.ndim == 1):
            raise ValueError("frequencies must be positive and stations a 1-D array")
        if self.stations.min() < mesh.y_nodes[0] or self.stations.max() > mesh.y_nodes[-1]:
            raise ValueError("every station must lie on the mesh's surface")
        self.mesh, self.modes, self.output = mesh, modes, output
        self.solver, self.device, self._gpu = solver, device, None
        self.keep_factors = bool(keep_factors) and solver == "superlu"
        self.workers = int(workers or os.environ.get("OMP_NUM_THREADS", 1) or 1)
        self._ops = {md: _Mode(md, mesh, bottom, self.stations) for md in modes}
        if solver == "cudss":
            from mtsolve.solvers.cudss import CudssFactorizer
            for o in self._ops.values():
                o.factorize = CudssFactorizer(o.indptr, o.indices, device)
        self.data_shape = (len(modes), self.freqs.size, self.stations.size, 2)

    def __call__(self, m: torch.Tensor) -> torch.Tensor:
        return apply(self, m)

    def _check(self, m):
        m = np.asarray(m, float)
        if m.ndim != 2 or m.shape[1] != self.mesh.n_cells or not np.isfinite(m).all():
            raise ValueError(f"m must be finite with shape (B, {self.mesh.n_cells}); got "
                             f"{m.shape}")
        return m

    def _tasks(self, B):
        return [(b, i, f) for b in range(B) for f in range(self.freqs.size)
                for i in range(len(self.modes))]

    def _map(self, fn, tasks):
        return list(self._imap(fn, tasks))

    def _imap(self, fn, tasks):
        """``fn`` over ``tasks`` on the worker threads, results yielded in order, so that a
        caller summing them holds a few at a time instead of all."""
        if self.workers <= 1 or len(tasks) <= 1:
            yield from (fn(t) for t in tasks)
            return
        with ThreadPoolExecutor(min(self.workers, len(tasks))) as ex:
            pending = [ex.submit(fn, t) for t in tasks[:2 * self.workers]]
            for k in range(len(tasks)):
                out = pending[k].result()
                pending[k] = None
                if k + 2 * self.workers < len(tasks):
                    pending.append(ex.submit(fn, tasks[k + 2 * self.workers]))
                yield out

    def _omega(self, f):
        return 2 * np.pi * self.freqs[f]

    def solve(self, m, keep: bool | None = None):
        """Per (sample, mode, frequency) the fields, station impedances and (if kept) the
        factors; ``m`` is ``(B, n_cells)``."""
        m = self._check(m)
        keep = (self.keep_factors if keep is None else keep) and self.solver == "superlu"
        tasks = self._tasks(m.shape[0])
        fn = lambda t: self._ops[self.modes[t[1]]].solve(m[t[0]], self._omega(t[2]), keep)
        return dict(zip(tasks, self._map(fn, tasks)))

    def data(self, m, states) -> np.ndarray:
        """The data array of the module docstring from the solved states."""
        B = np.asarray(m).shape[0]
        Z = np.zeros((B,) + self.data_shape[:-1], complex)
        for (b, i, f), st in states.items():
            Z[b, i, f] = st["Z"]
        out = np.empty(Z.shape + (2,))
        if self.output == "impedance":
            out[..., 0], out[..., 1] = Z.real, Z.imag
            return out
        sign = np.array([self._ops[md].sign for md in self.modes])[None, :, None, None]
        w = 2 * np.pi * self.freqs[None, None, :, None]
        out[..., 0] = np.log(np.abs(Z) ** 2 / (w * MU0))
        out[..., 1] = np.angle(sign * Z)
        return out

    def impedance(self, m) -> np.ndarray:
        """Complex ``Z`` ``(B, n_modes, n_freq, n_stations)`` (``Z_xy``, ``Z_yx``)."""
        m = self._check(m)
        Z = np.zeros((m.shape[0],) + self.data_shape[:-1], complex)
        for (b, i, f), st in self.solve(m, keep=False).items():
            Z[b, i, f] = st["Z"]
        return Z

    def _cotangent(self, st, v):
        """Station cotangent ``g`` with ``dL = Re sum g dZ`` from ``v`` ``(n_stations, 2)``."""
        if self.output == "impedance":
            return v[:, 0] - 1j * v[:, 1]
        return (2 * v[:, 0] - 1j * v[:, 1]) / st["Z"]

    def vjp(self, m, states, v) -> np.ndarray:
        """``J^T v`` ``(B, n_cells)`` for ``v`` of the data's shape, by adjoint solves."""
        m = self._check(m)
        v = np.asarray(v, float).reshape((m.shape[0],) + self.data_shape)

        def fn(t):
            b, i, f = t
            g = self._cotangent(states[t], v[b, i, f])
            return self._ops[self.modes[i]].vjp(m[b], self._omega(f), states[t], g)

        tasks = list(states)
        out = np.zeros(m.shape)
        for (b, _, _), gb in zip(tasks, self._map(fn, tasks)):
            out[b] += gb
        return out

    def jvp(self, m, dm, states=None) -> np.ndarray:
        """``J dm`` of the data's shape, by linearized solves (factors again if not kept)."""
        m = self._check(m)
        dm = np.asarray(dm, float).reshape(m.shape)
        states = self.solve(m) if states is None else states

        def fn(t):
            b, i, f = t
            st = states[t]
            dZ = self._ops[self.modes[i]].jvp(m[b], self._omega(f), st, dm[b])
            if self.output == "impedance":
                return np.stack([dZ.real, dZ.imag], -1)
            r = dZ / st["Z"]
            return np.stack([2 * r.real, r.imag], -1)

        tasks = list(states)
        out = np.zeros((m.shape[0],) + self.data_shape)
        for (b, i, f), d in zip(tasks, self._map(fn, tasks)):
            out[b, i, f] = d
        return out

    def _logrho_phase(self, i, f, Z):
        """``(ns, 2)``: ``log rho_a`` and phase of the station impedances ``Z``."""
        return np.stack([np.log(np.abs(Z) ** 2 / (self._omega(f) * MU0)),
                         np.angle(self._ops[self.modes[i]].sign * Z)], -1)

    def _need_logrho_phase(self):
        if self.output != "logrho_phase":
            raise ValueError("this method works on (log rho_a, phase) data; build the operator "
                             "with output='logrho_phase'")

    def misfit(self, m, observed, sd, grad: bool = True):
        """``0.5 |(d(m) - observed) / sd|^2`` per row of ``m`` ``(B, n_cells)``, its gradient
        and the data, fused: per sample, mode and frequency one factorization, the forward
        solve, the residual, the transpose solve with the same factors and the contraction,
        after which the factors and fields are freed (the layer's two passes factor twice
        when ``keep_factors=False``). ``observed`` has the data's shape, ``sd`` broadcasts to
        it. With ``solver="cudss"`` every step runs on the GPU (:mod:`mtsolve.mt2d.gpu`). Returns
        ``(values (B,), grads (B, n_cells) or None, data (B, *data_shape))``."""
        self._need_logrho_phase()
        m = self._check(m)
        if self.solver == "cudss":
            from mtsolve.mt2d.gpu import misfit_gpu
            return misfit_gpu(self, m, observed, sd, grad)
        obs = np.broadcast_to(np.asarray(observed, float), self.data_shape)
        sd = np.broadcast_to(np.asarray(sd, float), self.data_shape)

        def fn(t):
            b, i, f = t
            op, omega = self._ops[self.modes[i]], self._omega(f)
            st = op.state(m[b], omega)
            d = self._logrho_phase(i, f, st["Z"])
            res = (d - obs[i, f]) / sd[i, f]
            gr = None
            if grad:
                w = res / sd[i, f]
                gc = (2 * w[:, 0] - 1j * w[:, 1]) / st["Z"]
                gr = op.sensitivity(m[b], omega, st["c"], st["M"], st["lu"], st["u"], st["Z"],
                                    st["H"], gc).real
            st.clear()
            return 0.5 * np.sum(res * res), gr, d

        B, tasks = m.shape[0], self._tasks(m.shape[0])
        values, data = np.zeros(B), np.zeros((B,) + self.data_shape)
        grads = np.zeros(m.shape) if grad else None
        for (b, i, f), (v, g, d) in zip(tasks, self._imap(fn, tasks)):
            values[b] += v
            data[b, i, f] = d
            if grad:
                grads[b] += g
        return values, grads, data

    def _per_system(self, m, fn):
        """``fn(i, f, op, omega, state)`` for every mode ``i`` and frequency ``f`` at one model
        ``m`` ``(n_cells,)``, one factorization each, on the worker threads; yields ``((i, f),
        result)`` in order."""
        tasks = [(i, f) for f in range(self.freqs.size) for i in range(len(self.modes))]

        def run(t):
            i, f = t
            op, omega = self._ops[self.modes[i]], self._omega(f)
            st = op.state(m, omega)
            try:
                return fn(i, f, op, omega, st)
            finally:
                st.clear()

        return zip(tasks, self._imap(run, tasks))

    @staticmethod
    def _args(st):
        return st["c"], st["M"], st["lu"], st["u"], st["Z"], st["H"]

    def jvp_many(self, m, dM) -> np.ndarray:
        """``J dM`` ``(k, *data_shape)`` at one model ``m`` ``(n_cells,)`` for the columns of
        ``dM`` ``(n_cells, k)``: per frequency and mode one factorization and ``k + 1``
        solves."""
        self._need_logrho_phase()
        m = self._check(np.atleast_2d(m))[0]
        dM = np.asarray(dM, float).reshape(m.size, -1)

        def fn(i, f, op, omega, st):
            r = op.linearized(m, omega, *self._args(st), dM) / st["Z"][:, None]
            return np.stack([2 * r.real, r.imag], -1).transpose(1, 0, 2)

        out = np.zeros((dM.shape[1],) + self.data_shape)
        for (i, f), d in self._per_system(m, fn):
            out[:, i, f] = d
        return out

    def vjp_many(self, m, V) -> np.ndarray:
        """``J^T v`` ``(k, n_cells)`` at one model ``m`` for the rows of ``V`` ``(k,
        *data_shape)``: per frequency and mode one factorization and ``k + 1`` solves."""
        self._need_logrho_phase()
        m = self._check(np.atleast_2d(m))[0]
        V = np.asarray(V, float).reshape((-1,) + self.data_shape)

        def fn(i, f, op, omega, st):
            g = (2 * V[:, i, f, :, 0] - 1j * V[:, i, f, :, 1]).T / st["Z"][:, None]
            return op.sensitivity(m, omega, *self._args(st), g).real.T

        return sum(g for _, g in self._per_system(m, fn))

    def gauss_newton_product(self, m, dM, weight) -> np.ndarray:
        """``J^T diag(weight) J dM`` ``(k, n_cells)`` at one model for the columns of ``dM``
        ``(n_cells, k)``, ``weight`` broadcasting to the data's shape (``1 / sd^2`` for the
        misfit's Gauss-Newton Hessian): per frequency and mode one factorization and ``2 k +
        1`` solves."""
        self._need_logrho_phase()
        m = self._check(np.atleast_2d(m))[0]
        dM = np.asarray(dM, float).reshape(m.size, -1)
        weight = np.broadcast_to(np.asarray(weight, float), self.data_shape)

        def fn(i, f, op, omega, st):
            r = op.linearized(m, omega, *self._args(st), dM) / st["Z"][:, None]
            w0, w1 = weight[i, f, :, 0][:, None], weight[i, f, :, 1][:, None]
            g = (4 * w0 * r.real - 1j * w1 * r.imag) / st["Z"][:, None]
            return op.sensitivity(m, omega, *self._args(st), g).real.T

        return sum(g for _, g in self._per_system(m, fn))

    def sensitivities(self, m, consume, chunk: int = 64) -> None:
        """The Jacobian at one model ``m``, a frequency and mode at a time: ``consume(i, f,
        rows)`` receives ``rows`` ``(2 ns, n_cells)``, the gradients of ``log rho_a`` and phase
        at each station in the data's order. One transpose solve per station, ``chunk``
        stations at a time; ``consume`` runs on the worker threads."""
        self._need_logrho_phase()
        m = self._check(np.atleast_2d(m))[0]
        ns = self.stations.size

        def fn(i, f, op, omega, st):
            rows = np.empty((ns, 2, m.size))
            for s0 in range(0, ns, chunk):
                s1 = min(ns, s0 + chunk)
                g = np.zeros((ns, s1 - s0), complex)
                g[np.arange(s0, s1), np.arange(s1 - s0)] = 1.0 / st["Z"][s0:s1]
                sens = op.sensitivity(m, omega, *self._args(st), g)
                rows[s0:s1, 0], rows[s0:s1, 1] = 2 * sens.real.T, sens.imag.T
            consume(i, f, rows.reshape(2 * ns, m.size))

        for _ in self._per_system(m, fn):
            pass

    def factor_nnz(self, m, mode: str, frequency: float) -> int:
        """Nonzeros of ``L + U`` of one SuperLU factorization."""
        _, _, lu = self._ops[mode].factor(self._check(np.atleast_2d(m))[0],
                                          2 * np.pi * frequency)
        return int(lu.nnz)
