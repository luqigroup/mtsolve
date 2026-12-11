"""The 2-D tensor mesh: cell widths across strike, earth and air cell heights."""

from __future__ import annotations

import numpy as np


class TensorMesh:
    """A 2-D tensor mesh: cell widths ``hy`` (left to right), earth cell heights ``hz``
    (top down) and air cell heights ``hz_air`` (surface up), all in meters.

    ``y0`` is the ``y`` of the left edge. Earth cells are ordered row by row from the
    surface, so ``m.reshape(nz, ny)`` is the section as an image.
    """

    def __init__(self, hy, hz, hz_air=(), y0: float | None = None):
        self.hy, self.hz = np.asarray(hy, float), np.asarray(hz, float)
        self.hz_air = np.asarray(hz_air, float)
        for name, h in (("hy", self.hy), ("hz", self.hz), ("hz_air", self.hz_air)):
            if h.ndim != 1 or not np.all(h > 0):
                raise ValueError(f"{name} must be a 1-D array of positive widths; got {h!r}")
        if self.hy.size < 2 or self.hz.size < 2:
            raise ValueError("the mesh needs at least two cells in y and in z")
        self.y0 = -0.5 * self.hy.sum() if y0 is None else float(y0)
        self.ny, self.nz = self.hy.size, self.hz.size
        self.n_cells = self.ny * self.nz
        self.y_nodes = self.y0 + np.concatenate([[0.0], np.cumsum(self.hy)])
        self.z_nodes = np.concatenate([[0.0], np.cumsum(self.hz)])
        self.y_centers = 0.5 * (self.y_nodes[1:] + self.y_nodes[:-1])
        self.z_centers = 0.5 * (self.z_nodes[1:] + self.z_nodes[:-1])

    def refined(self, s: int) -> "TensorMesh":
        """Every cell split into ``s`` equal cells in each direction (same interfaces)."""
        sp_ = lambda h: np.repeat(h / s, s)
        return TensorMesh(sp_(self.hy), sp_(self.hz), sp_(self.hz_air), self.y0)


def geometric_cells(h0: float, growth: float, extent: float) -> np.ndarray:
    """Cells ``h0 growth^k`` (``k = 0, 1, ...``) until their sum reaches ``extent``."""
    if h0 <= 0 or growth < 1 or extent <= 0:
        raise ValueError(f"need h0 > 0, growth >= 1, extent > 0; got {h0}, {growth}, {extent}")
    out, total = [], 0.0
    while total < extent:
        out.append(h0 * growth ** len(out))
        total += out[-1]
    return np.array(out)


def padded_mesh(core_width: float, core_depth: float, dy: float, dz0: float,
                dz_growth: float, pad_growth: float = 1.3, pad_width: float = 1.5e6,
                depth: float = 1.0e6, air_height: float = 1.0e6) -> TensorMesh:
    """A padded mesh: uniform ``dy`` columns over ``core_width`` centered at ``y = 0`` with
    columns growing by ``pad_growth`` for ``pad_width`` beyond each side; rows from ``dz0``
    growing by ``dz_growth`` to ``core_depth``, then by ``pad_growth`` to ``depth``; air
    rows from ``dz0`` growing by ``pad_growth`` to ``air_height``."""
    pad = geometric_cells(dy * pad_growth, pad_growth, pad_width)
    hy = np.concatenate([pad[::-1], np.full(int(round(core_width / dy)), float(dy)), pad])
    core = geometric_cells(dz0, dz_growth, core_depth)
    rest = geometric_cells(core[-1] * pad_growth, pad_growth, depth - core.sum())
    return TensorMesh(hy, np.concatenate([core, rest]),
                      geometric_cells(dz0, pad_growth, air_height))

