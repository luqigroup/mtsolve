"""The 3-D tensor mesh: cell widths in ``x`` and ``y``, earth cell heights and air cell heights."""

from __future__ import annotations

import numpy as np


class TensorMesh3D:
    """A 3-D tensor mesh: widths ``hx``, ``hy`` and earth heights ``hz`` (top down) and air
    heights ``hz_air`` (surface up), in meters; ``z`` positive down, the surface at ``z = 0``.

    ``x0``, ``y0`` are the coordinates of the first nodes (default: the mesh centered on 0).
    Earth cells are ordered with ``x`` fastest, then ``y``, then ``z`` from the surface down, so
    ``m.reshape(nz, ny, nx)`` is the model as a volume. The full grid stacks the air rows on
    top, ``z_nodes_full`` from the top of the air.
    """

    def __init__(self, hx, hy, hz, hz_air, x0: float | None = None, y0: float | None = None):
        self.hx, self.hy = np.asarray(hx, float), np.asarray(hy, float)
        self.hz, self.hz_air = np.asarray(hz, float), np.asarray(hz_air, float)
        for name, h in (("hx", self.hx), ("hy", self.hy), ("hz", self.hz),
                        ("hz_air", self.hz_air)):
            if h.ndim != 1 or h.size < 2 or not np.all(h > 0):
                raise ValueError(f"{name} must hold at least two positive widths; got {h!r}")
        self.nx, self.ny, self.nz, self.na = (self.hx.size, self.hy.size, self.hz.size,
                                              self.hz_air.size)
        self.n_cells = self.nx * self.ny * self.nz
        self.x0 = -0.5 * self.hx.sum() if x0 is None else float(x0)
        self.y0 = -0.5 * self.hy.sum() if y0 is None else float(y0)
        self.x_nodes = self.x0 + np.concatenate([[0.0], np.cumsum(self.hx)])
        self.y_nodes = self.y0 + np.concatenate([[0.0], np.cumsum(self.hy)])
        self.z_nodes = np.concatenate([[0.0], np.cumsum(self.hz)])
        self.x_centers = 0.5 * (self.x_nodes[1:] + self.x_nodes[:-1])
        self.y_centers = 0.5 * (self.y_nodes[1:] + self.y_nodes[:-1])
        self.z_centers = 0.5 * (self.z_nodes[1:] + self.z_nodes[:-1])
        self.hz_full = np.concatenate([self.hz_air[::-1], self.hz])
        self.z_nodes_full = np.concatenate([[0.0], np.cumsum(self.hz_full)]) - self.hz_air.sum()
