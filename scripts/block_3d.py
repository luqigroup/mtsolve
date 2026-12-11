"""Apparent resistivity maps over a conductive block in a half-space with the MT3D operator.

Config: block_3d.json

    python scripts/block_3d.py
    python scripts/block_3d.py --solver bicgstab
"""

from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from projorg import checkpointsdir, plotsdir, setup_environment, upload_to_cloud

from mtsolve import MT3D, MU0, TensorMesh3D, geometric_cells
from mtsolve.utils.plotting import apply_style, save

CONFIG_FILE = "block_3d.json"


class Block3D:
    def __init__(self, args):
        self.args = args
        pad = geometric_cells(1e3, 1.5, 6e4)
        h = np.concatenate([pad[::-1], np.full(12, 1e3), pad])
        hz = np.concatenate([np.full(8, 250.0), geometric_cells(400.0, 1.4, 1e5)])
        self.mesh = mesh = TensorMesh3D(h, h, hz, geometric_cells(250.0, 1.8, 1e5))
        x, y, z = np.meshgrid(mesh.x_centers, mesh.y_centers, mesh.z_centers, indexing="ij")
        rho = np.full(x.shape, args.background_resistivity)
        rho[(np.abs(x) < 2e3) & (np.abs(y) < 3e3) & (z > 500) & (z < 2500)] = \
            args.block_resistivity
        self.m = -np.log(rho.transpose(2, 1, 0).ravel())
        s = np.linspace(-5.5e3, 5.5e3, args.n_stations)
        self.xs, self.ys = np.meshgrid(s, s, indexing="ij")
        self.op = MT3D(mesh, [1.0 / args.period], np.c_[self.xs.ravel(), self.ys.ravel()],
                       np.full(mesh.nz, 1.0 / args.background_resistivity), solver=args.solver)
        self.path = os.path.join(checkpointsdir(args.experiment), "impedance.npz")

    def train(self):
        np.savez(self.path, Z=self.op.impedance(self.m)[0, 0])

    def load_checkpoint(self):
        if not os.path.isfile(self.path):
            raise ValueError(f"Checkpoint does not exist: {self.path}")
        self.Z = np.load(self.path)["Z"]

    def visualize(self):
        apply_style()
        omega = 2 * np.pi / self.args.period
        n = self.args.n_stations
        fig, ax = plt.subplots(1, 2, figsize=(6.5, 2.8), layout="constrained")
        for k, (i, j, name) in enumerate(((0, 1, "xy"), (1, 0, "yx"))):
            rho = np.abs(self.Z[:, i, j]) ** 2 / (omega * MU0)
            im = ax[k].pcolormesh(self.ys / 1e3, self.xs / 1e3, np.log10(rho).reshape(n, n),
                                  cmap="viridis_r", vmin=0.5, vmax=2.2, shading="nearest")
            ax[k].add_patch(plt.Rectangle((-3, -2), 6, 4, fill=False, ls="--", ec="w"))
            ax[k].set(title=f"apparent resistivity, {name}", xlabel="y (km)", aspect="equal")
        ax[0].set_ylabel("x (km)")
        fig.colorbar(im, ax=ax[1], label="log10 (ohm m)")
        save(fig, os.path.join(plotsdir(self.args.experiment), "block_3d.png"))


if __name__ == "__main__":
    args = setup_environment(
        CONFIG_FILE, ignore_arg_list=["experiment_name", "gpu_id", "phase", "upload"],
        sequence_args_and_types=[])
    exp = Block3D(args)
    if args.phase == "train":
        exp.train()
    exp.load_checkpoint()
    exp.visualize()
    if args.upload:
        upload_to_cloud(args)
