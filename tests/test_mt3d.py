"""The 3-D magnetotelluric operator (:mod:`mtsolve.mt3d`): the 1-D limit and its order, the
adjoint, the linearization, and the GPU solvers against SuperLU.

Tolerances: adjoint identity to 1e-9 relative; central differences to 1e-6 of the largest
entry; the GPU solvers to 1e-8 relative (direct) and 1e-7 (BiCGStab at a relative residual of
1e-10)."""

from __future__ import annotations

import os

import numpy as np
import pytest
import torch

from mtsolve import MT3D, TensorMesh3D, geometric_cells, layered_impedance

F64 = torch.float64


def _layered_mesh(split: int):
    """Every row of a base mesh split into ``split`` equal rows (the interfaces stay)."""
    hz = np.concatenate([np.full(20, 100.0), geometric_cells(200.0, 1.3, 2e5)])
    ha = geometric_cells(100.0, 1.5, 2e5)
    sp_ = lambda h: np.repeat(h / split, split)
    return TensorMesh3D(np.full(4, 5e3), np.full(4, 5e3), sp_(hz), sp_(ha))


def _layered(mesh):
    zc = mesh.z_centers
    return np.where(zc < 500, 0.01, np.where(zc < 1500, 0.3, 0.003))


def test_layered_earth_converges_at_second_order():
    freqs = [10.0, 0.1]
    errs = []
    for split in (1, 2, 4):
        mesh = _layered_mesh(split)
        s = _layered(mesh)
        m = np.log(np.repeat(s, mesh.nx * mesh.ny))
        Z = MT3D(mesh, freqs, [[0.0, 0.0]], s).impedance(m)[0][:, 0]
        Zt = layered_impedance(s, mesh.hz[:-1], freqs)
        # a laterally uniform model under 1-D boundary values gives the 1-D answer
        assert np.allclose(Z[:, 1, 0], -Z[:, 0, 1], rtol=1e-10)
        assert np.abs(Z[:, 0, 0]).max() <= 1e-8 * np.abs(Z[:, 0, 1]).max()
        # the discrete 1-D solution against the exact one of the same layers on cell rows
        errs.append(np.abs(Z[:, 0, 1] / Zt - 1))
    rate = np.log2(np.array(errs[:-1]) / np.array(errs[1:]))
    assert np.all(rate > 1.7), (errs, rate)


@pytest.fixture(scope="module")
def setting():
    hx = np.concatenate([geometric_cells(2e3, 1.6, 3e4)[::-1], np.full(4, 1e3),
                         geometric_cells(2e3, 1.6, 3e4)])
    hz = np.concatenate([np.full(6, 200.0), geometric_cells(400, 1.5, 6e4)])
    mesh = TensorMesh3D(hx, hx[:-1], hz, geometric_cells(200, 1.8, 5e4))
    rng = np.random.default_rng(0)
    m = np.log(0.01) + 0.5 * rng.standard_normal(mesh.n_cells)
    st = np.array([[0.0, 0.0], [700.0, -1200.0], [-1500.0, 400.0]])
    op = MT3D(mesh, [3.0, 0.05], st, np.full(mesh.nz, 0.01))
    return mesh, op, m[None]


def test_dot_product(setting):
    mesh, op, m = setting
    rng = np.random.default_rng(1)
    v = rng.standard_normal(m.shape)
    Jv = op.jvp(m, v)
    w = rng.standard_normal(Jv.shape)
    lhs, rhs = np.sum(Jv * w), np.sum(v * op.vjp(m, op.solve(m), w))
    assert abs(lhs - rhs) <= 1e-9 * abs(lhs), (lhs, rhs)


def test_jvp_matches_central_differences(setting):
    mesh, op, m = setting
    v = np.random.default_rng(2).standard_normal(m.shape)
    h = 1e-6
    fd = (op.data(m + h * v, op.solve(m + h * v)) - op.data(m - h * v, op.solve(m - h * v)))
    Jv = op.jvp(m, v)
    assert np.abs(fd / (2 * h) - Jv).max() <= 1e-6 * np.abs(Jv).max()


def test_layer_backward_is_the_vjp(setting):
    mesh, op, m = setting
    x = torch.from_numpy(m.copy()).requires_grad_(True)
    d = op(x)
    w = torch.from_numpy(np.random.default_rng(3).standard_normal(d.shape))
    (g,) = torch.autograd.grad((d * w).sum(), x)
    assert np.allclose(g.numpy(), op.vjp(m, op.solve(m), w.numpy()), rtol=1e-12, atol=0)
    with pytest.raises(ValueError):
        op(x.float())


def _gpu_ok(solver):
    if not torch.cuda.is_available():
        return False
    if solver == "cudss":
        try:
            from mtsolve.solvers.cudss import _nvmath
            _nvmath()
        except ImportError:
            return False
    return True


@pytest.mark.parametrize("solver,rtol", [("cudss", 1e-8), ("bicgstab", 1e-7)])
def test_gpu_solvers_match_superlu(setting, solver, rtol):
    if not _gpu_ok(solver):
        pytest.skip(f"{solver} needs a GPU" + (" and nvmath-python" if solver == "cudss" else ""))
    mesh, op, m = setting
    gpu = MT3D(mesh, op.freqs, op.stations, np.full(mesh.nz, 0.01), solver=solver, rtol=1e-10)
    d0, d1 = op.data(m, op.solve(m)), gpu.data(m, gpu.solve(m))
    assert np.abs(d0 - d1).max() <= rtol * np.abs(d0).max()
    w = np.random.default_rng(4).standard_normal(d0.shape)
    g0, g1 = op.vjp(m, op.solve(m), w), gpu.vjp(m, gpu.solve(m), w)
    assert np.abs(g0 - g1).max() <= rtol * np.abs(g0).max()
