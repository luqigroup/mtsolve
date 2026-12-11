"""1-D layered earth: the surface impedance by the impedance recursion, and the plane-wave
field ``E(z)`` under a unit surface magnetic field, used for the 3-D boundary values.

Convention as everywhere in the package: time dependence ``exp(+i omega t)``, ``mu = mu_0``,
``z`` positive down with the surface at ``z = 0``, ``Z_xy = E_x / H_y``.
"""

from __future__ import annotations

import numpy as np

MU0 = 4e-7 * np.pi
"""Vacuum permeability (H/m)."""


def layered_impedance(sigma, thickness, frequencies) -> np.ndarray:
    """``Z_xy`` at the surface of a layered earth by the impedance recursion.

    ``sigma`` (S/m) top down, the last a half-space; ``thickness`` (m) of all but the
    last. Returns ``(n_freq,)`` complex; ``Z_yx = -Z_xy`` in 1-D.
    """
    sigma, h = np.asarray(sigma, float), np.asarray(thickness, float)
    if h.size != sigma.size - 1:
        raise ValueError(f"need one thickness fewer than layers; got {h.size}, {sigma.size}")
    w = 2 * np.pi * np.asarray(frequencies, float)[:, None]
    k = np.sqrt(1j * w * MU0 * sigma)
    zeta = 1j * w * MU0 / k
    Z = zeta[:, -1]
    for j in range(sigma.size - 2, -1, -1):
        t = np.tanh(k[:, j] * h[j])
        Z = zeta[:, j] * (Z + zeta[:, j] * t) / (zeta[:, j] + Z * t)
    return Z



def layered_field(sigma, thickness, frequency: float, z) -> np.ndarray:
    """The plane-wave ``E_x(z)`` of a layered earth under ``H_y = 1`` at the surface.

    In the earth each layer carries a down- and an up-going wave, written with decaying
    exponentials only (``E = A e^{-k d} + B e^{-k (h - d)}``, ``d`` the depth below the layer's
    top, ``h`` its thickness), so that deep layers neither overflow nor cancel; the impedance
    at the layer's bottom fixes ``B / A``. In the air (``z < 0``) ``H_y`` is constant and
    ``E_x = Z - i omega mu z``. ``E_x(0) = Z_xy`` of :func:`layered_impedance`.

    Args:
        sigma, thickness: As in :func:`layered_impedance`.
        frequency: One frequency (Hz).
        z: Depths (m), negative in the air.

    Returns:
        ``E_x`` at ``z``, complex.
    """
    sigma, h = np.asarray(sigma, float), np.asarray(thickness, float)
    z = np.asarray(z, float)
    if h.size != sigma.size - 1:
        raise ValueError(f"need one thickness fewer than layers; got {h.size}, {sigma.size}")
    iwm = 2j * np.pi * frequency * MU0
    k = np.sqrt(iwm * sigma)
    zeta = iwm / k
    n = sigma.size
    Zb = np.empty(n, complex)              # impedance at the bottom of each layer
    Ztop = np.empty(n, complex)
    Ztop[-1] = zeta[-1]
    for j in range(n - 2, -1, -1):
        Zb[j] = Ztop[j + 1]
        t = np.tanh(k[j] * h[j])
        Ztop[j] = zeta[j] * (Zb[j] + zeta[j] * t) / (zeta[j] + Zb[j] * t)
    tops = np.concatenate([[0.0], np.cumsum(h)])
    Etop = np.empty(n, complex)
    Etop[0] = Ztop[0]
    for j in range(n - 1):
        rho = (Zb[j] - zeta[j]) / (Zb[j] + zeta[j])
        e = np.exp(-k[j] * h[j])
        A = Etop[j] / (1 + rho * e * e)
        Etop[j + 1] = A * e * (1 + rho)
    out = np.empty(z.shape, complex)
    air = z < 0
    out[air] = Ztop[0] - iwm * z[air]
    layer = np.clip(np.searchsorted(tops, z, side="right") - 1, 0, n - 1)
    d = z - tops[layer]
    for j in np.unique(layer[~air]):
        s = (~air) & (layer == j)
        if j == n - 1:
            out[s] = Etop[j] * np.exp(-k[j] * d[s])
            continue
        rho = (Zb[j] - zeta[j]) / (Zb[j] + zeta[j])
        e = np.exp(-k[j] * h[j])
        A = Etop[j] / (1 + rho * e * e)
        out[s] = A * (np.exp(-k[j] * d[s]) + rho * e * np.exp(-k[j] * (h[j] - d[s])))
    return out
