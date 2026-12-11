<h1 align="center">mtsolve: magnetotelluric forward and adjoint solves in 2-D and 3-D on CPU and GPU</h1>

`mtsolve` maps a log-conductivity model to magnetotelluric data and back: the forward solve,
the adjoint gradient and the linearized map. Each operator is also a PyTorch layer, and every
solve runs in double precision on CPU or GPU.

- **2-D** (`MT2D`): TE and TM modes, discretized on the node grid of Egbert and Kelbert (2012).
  The solvers are SuperLU on CPU or NVIDIA cuDSS on GPU. With cuDSS the fused misfit and
  gradient run entirely on the GPU. The output is the log apparent resistivity and phase, or
  the impedance.
- **3-D** (`MT3D`): the electric field on the edges of a staggered grid (Mackie et al., 1994),
  with plane-wave boundary values from a layered model. The solvers are SuperLU, cuDSS, or
  BiCGStab on GPU with the divergence correction of Smith (1996) as used in ModEM. The output
  is the full impedance tensor.

<p align="center">
  <img src="docs/figures/inversion_2d.png" width="100%"><br>
  <em>A 2-D inversion through the <code>MT2D</code> layer: true and recovered resistivity, and the data misfit.</em>
</p>

<p align="center">
  <img src="docs/figures/block_3d.png" width="60%"><br>
  <em>Apparent resistivity from <code>MT3D</code> over a conductive block (dashed outline).</em>
</p>

## Installation

```bash
git clone https://github.com/luqigroup/mtsolve
cd mtsolve/
pip install -e .          # CPU
pip install -e .[gpu]     # adds nvmath-python and cuDSS for solver="cudss"
```

To keep torch's CUDA libraries untouched, install the GPU packages into a separate folder
and set `MTSOLVE_GPULIBS` to it (see `mtsolve/solvers/cudss.py`).

## Usage

```python
import numpy as np, torch
from mtsolve import MT2D, padded_mesh

mesh = padded_mesh(core_width=20e3, core_depth=10e3, dy=500.0, dz0=50.0, dz_growth=1.2)
op = MT2D(mesh, frequencies=[10.0, 1.0, 0.1], stations=np.linspace(-8e3, 8e3, 17))
m = torch.full((mesh.n_cells,), np.log(0.01), dtype=torch.float64, requires_grad=True)
d = op(m)                  # log apparent resistivity and phase, (2, n_freq, n_stations, 2)
d.sum().backward()         # m.grad by adjoint solves
```

`MT3D(mesh3d, frequencies, stations_xy, boundary_sigma)` works the same way and returns the
impedance tensor. Pass `solver="cudss"` (either operator) or `solver="bicgstab"` (3-D) to
solve on the GPU.

## Examples

Each script reads its config in `configs/` and writes its figure under `plots/`.

```bash
python scripts/layered_earth.py    # 2-D and 3-D against the exact layered-earth curve
python scripts/inversion_2d.py     # a 2-D inversion with L-BFGS through the layer
python scripts/block_3d.py         # apparent resistivity maps over a 3-D block
```

Any config field can be overridden on the command line, for example
`python scripts/inversion_2d.py --solver cudss`.

## Tests

```bash
pytest tests/ -v
```

The tests check the 1-D limit and its second-order convergence, published 2-D references
(Weaver et al., 1985; COMMEMI 2D-1), adjoint identities, finite differences, and the GPU
solvers against SuperLU.

## Questions

Please contact alisk@ucf.edu for questions.
