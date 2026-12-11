"""The GPU solver of the 2-D magnetotelluric operator (``MT2D(solver="cudss")``,
:mod:`mtsolve.solvers.cudss`) against SuperLU on CPU: data, misfit values and gradients, the
torch layer's backward pass, the linearized map, and the refusal of a stale factorization.

Skipped without a GPU or without ``nvmath-python`` (install note in the module). Tolerances:
1e-8 relative, the TE systems' rounding (the two factorizations agree to about 1e-10 on the
Curnamona mesh); the adjoint identity to 1e-10 as in ``test_mt2d.py``."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from mtsolve import MT2D, padded_mesh

if not torch.cuda.is_available():
    pytest.skip("no GPU", allow_module_level=True)
try:
    from mtsolve.solvers.cudss import _nvmath
    _nvmath()
except ImportError:
    pytest.skip("nvmath-python with cuDSS is not installed", allow_module_level=True)

F64 = torch.float64
RTOL = 1e-8


@pytest.fixture(scope="module")
def setting():
    mesh = padded_mesh(core_width=20e3, core_depth=10e3, dy=1000.0, dz0=100.0, dz_growth=1.2,
                       pad_growth=1.5, pad_width=200e3, depth=200e3, air_height=200e3)
    yc, zc = (a.ravel() for a in np.meshgrid(mesh.y_centers, mesh.z_centers))
    m = np.log(0.01) + 0.5 * np.sin(yc / 4e3) * np.cos(zc / 3e3)
    m[(np.abs(yc - 2e3) < 3e3) & (zc > 1e3) & (zc < 4e3)] = 0.0
    m2 = np.stack([m, m + 0.3 * np.cos(yc / 5e3)])
    return mesh, m2, [0.01, 1.0, 30.0, 1000.0], np.linspace(-8.3e3, 8.7e3, 7)


def _pair(setting, **kw):
    mesh, _, freqs, stations = setting
    return (MT2D(mesh, freqs, stations, **kw), MT2D(mesh, freqs, stations, solver="cudss", **kw))


def _close(a, b, rtol=RTOL):
    assert np.abs(a - b).max() <= rtol * np.abs(a).max(), np.abs(a - b).max() / np.abs(a).max()


def test_symmetric_matrices(setting):
    mesh, m, freqs, _ = setting
    cpu, _ = _pair(setting)
    for o in cpu._ops.values():
        c, M = o.coefficients(m[0], 2 * np.pi * freqs[0])
        A = o.matrix(c, M)
        assert abs(A - A.T).max() <= 1e-14 * abs(A).max()


@pytest.mark.parametrize("workers", [1, 3])
def test_misfit_value_gradient_and_data(setting, workers):
    _, m, _, _ = setting
    cpu, gpu = _pair(setting, workers=workers)
    obs = cpu.misfit(m[:1], np.zeros(cpu.data_shape), 1.0, grad=False)[2][0]
    obs = obs + 0.05 * np.random.default_rng(0).standard_normal(obs.shape)
    v0, g0, d0 = cpu.misfit(m, obs, 0.05)
    v1, g1, d1 = gpu.misfit(m, obs, 0.05)
    _close(v0, v1)
    _close(d0, d1)
    _close(g0, g1)


def test_layer_backward_matches(setting):
    _, m, _, _ = setting
    out = []
    for op in _pair(setting, keep_factors=True, workers=2):
        x = torch.from_numpy(m.copy()).requires_grad_(True)
        d = op(x)
        w = torch.from_numpy(np.random.default_rng(1).standard_normal(d.shape))
        (g,) = torch.autograd.grad((d * w).sum(), x)
        out.append((d.detach().numpy(), g.numpy()))
    _close(out[0][0], out[1][0])
    _close(out[0][1], out[1][1])


def test_jvp_and_vjp_adjoint_on_the_gpu(setting):
    _, m, _, _ = setting
    _, gpu = _pair(setting, workers=2)
    states = gpu.solve(m[:1])
    rng = np.random.default_rng(2)
    v = rng.standard_normal(m[:1].shape)
    Jv = gpu.jvp(m[:1], v, states)
    w = rng.standard_normal(Jv.shape)
    lhs, rhs = np.sum(Jv * w), np.sum(v * gpu.vjp(m[:1], states, w))
    assert abs(lhs - rhs) <= 1e-10 * abs(lhs)
    cpu, _ = _pair(setting)
    _close(cpu.jvp(m[:1], v), Jv)


def test_stale_factorization_is_refused(setting):
    mesh, m, freqs, _ = setting
    _, gpu = _pair(setting, workers=1)
    o = gpu._ops["tm"]
    _, _, f1 = o.factor(m[0], 2 * np.pi * freqs[0])
    _, _, f2 = o.factor(m[0], 2 * np.pi * freqs[1])
    with pytest.raises(RuntimeError):
        f1.solve(np.ones(o.free.size))
    f2.solve(np.ones(o.free.size))
