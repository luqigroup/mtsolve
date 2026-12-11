"""Magnetotelluric forward and adjoint solves in 2-D and 3-D, on CPU and GPU, as
differentiable PyTorch layers."""

from mtsolve.layered import MU0, layered_field, layered_impedance
from mtsolve.mt2d.mesh import TensorMesh, geometric_cells, padded_mesh
from mtsolve.mt2d.operator import MT2D
from mtsolve.mt3d.mesh import TensorMesh3D
from mtsolve.mt3d.operator import MT3D

__version__ = "0.1.0"

__all__ = ["MU0", "MT2D", "MT3D", "TensorMesh", "TensorMesh3D", "geometric_cells",
           "layered_field", "layered_impedance", "padded_mesh"]
