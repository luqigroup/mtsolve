"""The fused BiCGStab kernels on the GPU against the same arithmetic in torch."""

import pytest
import torch

from mtsolve.solvers import fused

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")


def _random(g, *shape):
    return torch.randn(*shape, generator=g, dtype=torch.complex128)


@cuda
def test_fused_kernels_match_torch():
    g = torch.Generator().manual_seed(0)
    k, n = 2, 5000
    r, p, v, s, t, r0, x, y, z = (_random(g, k, n) for _ in range(9))
    w = _random(g, n)
    a, b, c = (_random(g, k) for _ in range(3))
    gpu = lambda *xs: [u.cuda() for u in xs]

    p_cpu, p_gpu = p.clone(), p.cuda()
    y_cpu = fused.direction(r, p_cpu, v, w, a, b)
    y_gpu = fused.direction(*gpu(r), p_gpu, *gpu(v, w, a, b))
    torch.testing.assert_close(y_gpu.cpu(), y_cpu)
    torch.testing.assert_close(p_gpu.cpu(), p_cpu)

    for got, want in zip(fused.step(*gpu(r, v, w, a)), fused.step(r, v, w, a)):
        torch.testing.assert_close(got.cpu(), want)
    torch.testing.assert_close(fused.dots(*gpu(r, v)).cpu(), fused.dots(r, v))
    torch.testing.assert_close(fused.dots(*gpu(r, v, s, t)).cpu(), fused.dots(r, v, s, t))

    x_cpu, r_cpu, x_gpu, r_gpu = x.clone(), r.clone(), x.cuda(), r.cuda()
    want = fused.update(x_cpu, r_cpu, y, z, s, t, r0, a, c)
    got = fused.update(x_gpu, r_gpu, *gpu(y, z, s, t, r0, a, c))
    torch.testing.assert_close(got.cpu(), want)
    torch.testing.assert_close(x_gpu.cpu(), x_cpu)
    torch.testing.assert_close(r_gpu.cpu(), r_cpu)


@cuda
@pytest.mark.parametrize("shape, k", [((300, 300), 2), ((300, 170), 3), ((170, 300), 1)])
def test_padded_matrix_product(shape, k):
    import numpy as np
    import scipy.sparse as sp
    rng = np.random.default_rng(0)
    A = sp.random(*shape, density=0.05, random_state=rng, format="csr")
    A = A + 1j * sp.random(*shape, density=0.05, random_state=rng, format="csr")
    X = rng.standard_normal((k, shape[1])) + 1j * rng.standard_normal((k, shape[1]))
    got = fused.Matrix(A, "cuda") @ torch.from_numpy(X).cuda()
    np.testing.assert_allclose(got.cpu().numpy(), (A @ X.T).T, rtol=1e-12, atol=1e-12)
