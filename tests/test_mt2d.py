"""The 2-D magnetotelluric operator (:mod:`mtsolve.mt2d`): the 1-D limit and its order,
two published 2-D references, the adjoint, the gradient, symmetry.

References: Weaver, Le Quang and Fischer (1985, Geophys. J. Int. 82, 263, Table 1; the
three-segment slab over a perfect conductor, B-polarization, read from the paper) with its
closed form evaluated here by mode matching; COMMEMI 2D-1 (Zhdanov et al. 1997, Table B.8, as
quoted in Bihlo et al. 2016, arXiv:1603.09311, Table 2: mean and standard deviation of the
participating codes; geometry from their text and from escript's ``test_commemi1.py``).

Tolerances: adjoint identities to 1e-10 relative (rounding is about 1e-14); the Taylor
remainder's slope in log-log within 0.1 of 2 (first order: of 1); references as stated."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from mtsolve import (MT2D, MU0, TensorMesh, geometric_cells, layered_impedance,
                               padded_mesh)

F64 = torch.float64


def _fitted(h0, growth, extent):
    """Geometric cells scaled to sum to ``extent`` exactly (layer interfaces on nodes)."""
    c = geometric_cells(h0, growth, extent)
    return c * (extent / c.sum())


# --- 1. the 1-D limit ---------------------------------------------------------------------

def test_layered_earth_converges_at_second_order():
    sig, thick = np.array([0.01, 0.1, 0.001]), np.array([2000.0, 8000.0])
    freqs = np.logspace(-3, 3, 13)
    hz = np.concatenate([_fitted(20, 1.15, 2000), _fitted(200, 1.15, 8000),
                         _fitted(1000, 1.2, 10000)])
    base = TensorMesh(np.full(4, 1000.0), hz, geometric_cells(20, 1.5, 5000))
    Za = layered_impedance(sig, thick, freqs)
    # the recursion itself: a half-space and a layer of the same conductivity
    Zh = np.sqrt(1j * 2 * np.pi * freqs * MU0 / 0.01)
    assert np.allclose(layered_impedance([0.01, 0.01], [500.0], freqs), Zh, rtol=1e-13)
    errs = []
    for s in (1, 2, 4):
        mesh = base.refined(s)
        zc = np.repeat(mesh.z_centers, mesh.ny)
        m = np.log(np.where(zc < 2000, 0.01, np.where(zc < 10000, 0.1, 0.001)))
        Z = MT2D(mesh, freqs, [-500.0, 0.0, 700.0], output="impedance").impedance(m[None])[0]
        errs.append([np.abs(Z[0] - Za[:, None]).max(axis=-1) / np.abs(Za),   # Z_xy
                     np.abs(Z[1] + Za[:, None]).max(axis=-1) / np.abs(Za)])  # Z_yx = -Z_xy
    errs = np.array(errs).max(axis=-1)  # (level, mode): worst frequency
    order = np.log2(errs[:-1] / errs[1:])
    assert np.all((order > 1.8) & (order < 2.2)), order
    assert errs[-1].max() < 1e-3, errs


# --- 2. published 2-D references --------------------------------------------------------

WEAVER = dict(sigma=(0.1, 1.0, 0.5), a=10e3, d=50e3, period=300.0)
WEAVER_TABLE = {-52: -308 - 292j, -25: -322 - 287j, -15: -348 - 303j, -7: -59.4 - 85.1j,
                0: -83.4 - 99.1j, 7: -82.1 - 92.8j, 15: -138 - 130j, 30: -129 - 128j,
                50: -129 - 129j}
"""Weaver et al. (1985) Table 1, ``V / B_0`` (V/m/T) on ``z = 0`` at ``y`` (km); the contacts
``y = -10, 10`` (where ``V`` jumps) are left out."""


def weaver_surface_ey(y, n_modes=4000):
    """``E_y / B_0`` on ``z = 0`` of the Weaver et al. (1985) model, by matching the sine
    modes ``sin((n - 1/2) pi z / d)`` (the same in every segment) across the contacts."""
    s = np.array(WEAVER["sigma"])
    a, d = WEAVER["a"], WEAVER["d"]
    k = np.sqrt(1j * 2 * np.pi / WEAVER["period"] * MU0 * s)
    rho = 1 / s
    lam = (np.arange(1, n_modes + 1) - 0.5) * np.pi / d
    p = np.sqrt(lam[:, None] ** 2 + k ** 2)
    c = (2 / d) * lam[:, None] / (lam[:, None] ** 2 + k ** 2)  # sine coefficients of 1-D H
    E = np.exp(-2 * p[:, 1] * a)
    M = np.zeros((lam.size, 4, 4), complex)
    rhs = np.zeros((lam.size, 4), complex)
    # modes P e^{p1(y+a)}, Q e^{p2(y-a)} + R e^{-p2(y+a)}, S e^{-p3(y-a)}: H, rho dH/dy match
    M[:, 0, :3] = np.stack([np.ones_like(E), -E, -np.ones_like(E)], -1)
    rhs[:, 0] = c[:, 1] - c[:, 0]
    M[:, 1, :3] = np.stack([rho[0] * p[:, 0], -rho[1] * p[:, 1] * E, rho[1] * p[:, 1]], -1)
    M[:, 2, 1:] = np.stack([np.ones_like(E), E, -np.ones_like(E)], -1)
    rhs[:, 2] = c[:, 2] - c[:, 1]
    M[:, 3, 1:] = np.stack([rho[1] * p[:, 1], -rho[1] * p[:, 1] * E, rho[2] * p[:, 2]], -1)
    P, Q, R, S = np.linalg.solve(M, rhs[..., None])[..., 0].T
    out = []
    for yy in np.atleast_1d(y):
        if yy < -a:
            j, an = 0, P * np.exp(p[:, 0] * (yy + a))
        elif yy > a:
            j, an = 2, S * np.exp(-p[:, 2] * (yy - a))
        else:
            j, an = 1, Q * np.exp(p[:, 1] * (yy - a)) + R * np.exp(-p[:, 1] * (yy + a))
        out.append(rho[j] * (-k[j] * np.tanh(k[j] * d) + np.sum(lam * an)) / MU0)
    return np.array(out)


def _weaver_numeric(h, y):
    pad = geometric_cells(1.2 * h, 1.2, 600e3)
    mesh = TensorMesh(np.concatenate([pad[::-1], np.full(int(120e3 / h), h), pad]),
                      np.full(int(WEAVER["d"] / h), h))
    yc = np.tile(mesh.y_centers, mesh.nz)
    a, s = WEAVER["a"], WEAVER["sigma"]
    m = np.log(np.where(yc < -a, s[0], np.where(yc > a, s[2], s[1])))
    op = MT2D(mesh, [1 / WEAVER["period"]], y, modes=("tm",), bottom="conductor")
    return op.impedance(m[None])[0, 0, 0] / MU0  # E_y / (mu_0 H_x), H_x = 1


def test_weaver_b_polarization():
    y = np.array(sorted(WEAVER_TABLE), float)
    table = np.array([WEAVER_TABLE[v] for v in y])
    exact = weaver_surface_ey(y * 1e3)
    assert np.allclose(weaver_surface_ey(y * 1e3, 1000), exact, rtol=1e-10)  # series converged
    # the closed form reproduces the printed three figures (half a unit of the last one)
    for part in (np.real, np.imag):
        ulp = 10.0 ** (np.floor(np.log10(np.abs(part(table)))) - 2)
        assert np.all(np.abs(part(exact) - part(table)) <= 0.5 * ulp + 1e-9), part(exact)
    err = [np.max(np.abs(_weaver_numeric(h, y * 1e3) - exact) / np.abs(exact))
           for h in (1000.0, 500.0)]
    assert err[1] < 2e-3 and err[0] / err[1] > 3.0, err
    assert np.max(np.abs(_weaver_numeric(500.0, y * 1e3) - table) / np.abs(table)) < 5e-3


COMMEMI_2D1 = {"te": [(7.60, 1.04), (13.92, 1.82), (50.70, 2.48), (95.94, 2.75), (103.92, 0.80)],
               "tm": [(10.13, 0.96), (48.07, 3.65), (94.27, 0.79), (98.40, 0.40), (99.71, 0.64)]}
"""Apparent resistivity (ohm m), mean and standard deviation over the COMMEMI codes, at
``y = 0, 0.5, 1, 2, 4`` km (Bihlo et al. 2016, Table 2)."""


def test_commemi_2d1_within_the_spread_of_the_codes():
    # 0.5 ohm m block, |y| < 500 m, 250 m < z < 2,250 m, in 100 ohm m, at 10 Hz
    h = 50.0
    pad = geometric_cells(1.2 * h, 1.2, 1e5)
    mesh = TensorMesh(np.concatenate([pad[::-1], np.full(200, h), pad]),
                      np.concatenate([np.full(60, h), pad]), geometric_cells(h, 1.2, 1e5))
    yc, zc = (a.ravel() for a in np.meshgrid(mesh.y_centers, mesh.z_centers))
    block = (np.abs(yc) < 500) & (zc > 250) & (zc < 2250)
    m = np.log(np.where(block, 2.0, 0.01))
    op = MT2D(mesh, [10.0], [0.0, 500.0, 1000.0, 2000.0, 4000.0])
    rho_a = np.exp(op.data(m[None], op.solve(m[None]))[0, :, 0, :, 0])
    for i, mode in enumerate(op.modes):
        ref = np.array(COMMEMI_2D1[mode])
        assert np.all(np.abs(rho_a[i] - ref[:, 0]) <= ref[:, 1]), (mode, rho_a[i])


# --- 3-5. adjoint, gradient, symmetry ----------------------------------------------------

@pytest.fixture(scope="module")
def setting():
    mesh = padded_mesh(core_width=20e3, core_depth=10e3, dy=1000.0, dz0=100.0, dz_growth=1.2,
                       pad_growth=1.5, pad_width=200e3, depth=200e3, air_height=200e3)
    yc, zc = (a.ravel() for a in np.meshgrid(mesh.y_centers, mesh.z_centers))
    m = np.log(0.01) + 0.5 * np.sin(yc / 4e3) * np.cos(zc / 3e3)
    m[(np.abs(yc - 2e3) < 3e3) & (zc > 1e3) & (zc < 4e3)] = 0.0
    return mesh, m[None], [0.01, 1.0, 30.0], np.linspace(-8.3e3, 8.7e3, 7)


@pytest.mark.parametrize("output", ["logrho_phase", "impedance"])
@pytest.mark.parametrize("keep", [True, False])
def test_dot_product(setting, output, keep):
    mesh, m, freqs, stations = setting
    op = MT2D(mesh, freqs, stations, output=output, keep_factors=keep, workers=2)
    states = op.solve(m)
    rng = np.random.default_rng(1)
    v = rng.standard_normal(m.shape)
    Jv = op.jvp(m, v, states)
    for i in range(len(op.modes)):  # each mode on its own
        w = np.zeros(Jv.shape)
        w[:, i] = rng.standard_normal(w[:, i].shape)
        lhs, rhs = np.sum(Jv * w), np.sum(v * op.vjp(m, states, w))
        assert abs(lhs - rhs) <= 1e-10 * abs(lhs), (op.modes[i], lhs, rhs)


def test_jvp_matches_central_differences(setting):
    mesh, m, freqs, stations = setting
    op = MT2D(mesh, freqs, stations, output="impedance")
    v = np.random.default_rng(2).standard_normal(m.shape)
    h = 1e-6
    fd = (op.data(m + h * v, op.solve(m + h * v)) - op.data(m - h * v, op.solve(m - h * v)))
    Jv = op.jvp(m, v)
    assert np.abs(fd / (2 * h) - Jv).max() <= 1e-6 * np.abs(Jv).max()


def test_jacobian_blocks_agree_with_single_products(setting):
    mesh, m, freqs, stations = setting
    op = MT2D(mesh, freqs, stations, workers=2)
    rng = np.random.default_rng(3)
    dM = rng.standard_normal((mesh.n_cells, 3))
    V = rng.standard_normal((2,) + op.data_shape)
    weight = rng.uniform(0.5, 2.0, op.data_shape)
    J = op.jvp_many(m[0], dM)
    for k in range(dM.shape[1]):
        np.testing.assert_allclose(J[k], op.jvp(m, dM[:, k][None])[0], rtol=1e-10, atol=1e-12)
    JtV = op.vjp_many(m[0], V)
    for k in range(V.shape[0]):
        np.testing.assert_allclose(JtV[k], op.vjp(m, op.solve(m), V[k][None])[0], rtol=1e-10,
                                   atol=1e-12)
    np.testing.assert_allclose(op.gauss_newton_product(m[0], dM, weight),
                               op.vjp_many(m[0], weight * J), rtol=1e-10, atol=1e-12)
    rows = {}
    op.sensitivities(m[0], lambda i, f, r: rows.__setitem__((i, f), r))
    for (i, f), r in rows.items():
        np.testing.assert_allclose(r @ dM, J[:, i, f].reshape(3, -1).T, rtol=1e-10, atol=1e-12)


def test_taylor_remainders_of_a_misfit(setting):
    mesh, m, freqs, stations = setting
    op = MT2D(mesh, freqs, stations, workers=2)
    gen = torch.Generator().manual_seed(3)
    m0 = torch.from_numpy(m[0]).requires_grad_(True)
    with torch.no_grad():
        d_obs = op(m0) + 0.05 * torch.randn(op.data_shape, generator=gen, dtype=F64)
    misfit = lambda x: 0.5 * ((op(x) - d_obs) ** 2).sum()
    f0 = misfit(m0)
    (g,) = torch.autograd.grad(f0, m0)
    dm = torch.randn(m0.shape, generator=gen, dtype=F64)
    hs = 10.0 ** -np.arange(1, 6)
    with torch.no_grad():
        f = np.array([float(misfit(m0 + h * dm)) for h in hs])
    r0 = np.abs(f - float(f0))
    r1 = np.abs(f - float(f0) - hs * float(g @ dm))
    s0 = np.diff(np.log10(r0)) / np.diff(np.log10(hs))
    s1 = np.diff(np.log10(r1)) / np.diff(np.log10(hs))
    assert np.all(np.abs(s0[1:] - 1) < 0.1), s0  # the first step leaves the linear range
    assert np.all(np.abs(s1 - 2) < 0.1), s1


def test_keep_factors_gives_the_same_gradient(setting):
    mesh, m, freqs, stations = setting
    w = np.random.default_rng(4).standard_normal((1,) + (2, len(freqs), len(stations), 2))
    g = [MT2D(mesh, freqs, stations, keep_factors=k).vjp(m, MT2D(
        mesh, freqs, stations, keep_factors=k).solve(m), w) for k in (True, False)]
    assert np.allclose(g[0], g[1], rtol=1e-10, atol=1e-14 * np.abs(g[0]).max())


def test_mirror_symmetry_and_symmetric_matrix():
    h = 100.0
    pad = geometric_cells(1.3 * h, 1.3, 5e4)
    hy = np.concatenate([pad[::-1], np.full(60, h), pad])
    mesh = TensorMesh(hy, np.concatenate([np.full(30, h), pad]), geometric_cells(h, 1.3, 5e4))
    yc, zc = (a.ravel() for a in np.meshgrid(mesh.y_centers, mesh.z_centers))
    m = np.log(0.01) + np.cos(yc / 700.0) * np.exp(-zc / 1e3)  # even in y
    st = np.array([-2250.0, -1000.0, -330.0, 330.0, 1000.0, 2250.0])
    op = MT2D(mesh, [0.1, 10.0], st, output="impedance")
    Z = op.impedance(m[None])[0]
    assert np.allclose(Z, Z[..., ::-1], rtol=1e-10, atol=0)
    for mode in op.modes:
        A = op._ops[mode].matrix(*op._ops[mode].coefficients(m, 2 * np.pi * 10.0))
        assert abs(A - A.T).max() == 0.0


def test_layer_interface():
    mesh = padded_mesh(5e3, 3e3, 500.0, 100.0, 1.3, 1.5, 3e4, 3e4, 3e4)
    op = MT2D(mesh, [1.0], [0.0])
    m = torch.full((mesh.n_cells,), np.log(0.01), dtype=F64)
    d = op(m)
    assert d.shape == op.data_shape
    # a half-space on a coarse mesh (accuracy is the first test's): 100 ohm m and 45 degrees
    assert torch.allclose(d[..., 0], torch.tensor(np.log(100.0), dtype=F64), atol=0.05)
    assert torch.allclose(d[..., 1], torch.tensor(np.pi / 4, dtype=F64), atol=0.03)
    with pytest.raises(ValueError):
        op(m.float())
    with pytest.raises(ValueError):
        MT2D(mesh, [1.0], [1e9])
    with pytest.raises(ValueError):
        MT2D(TensorMesh(mesh.hy, mesh.hz), [1.0], [0.0], modes=("te",))


def test_an_in_place_change_of_m_after_the_forward_pass_does_not_change_the_gradient():
    # the layer keeps its own copy of m
    mesh = padded_mesh(20e3, 10e3, 1000.0, 100.0, 1.3)
    op = MT2D(mesh, np.array([1.0, 0.1]), np.linspace(-5e3, 5e3, 5), keep_factors=True, workers=1)
    rng = np.random.default_rng(0)
    m0 = np.log(1e-2) + 0.3 * rng.standard_normal(mesh.n_cells)
    w = torch.from_numpy(rng.standard_normal(op.data_shape))
    grads = []
    for poke in (False, True):
        m = torch.tensor(m0, requires_grad=True)
        out = op(m[None])
        if poke:
            with torch.no_grad():
                m.add_(0.5)
        (out[0] * w).sum().backward()
        grads.append(m.grad.clone())
    assert torch.equal(grads[0], grads[1])
