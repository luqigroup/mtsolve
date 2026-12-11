"""Apparent resistivity and phase of a three-layer earth from MT2D and MT3D against the exact
1-D curve.

Config: layered_earth.json

    python scripts/layered_earth.py
    python scripts/layered_earth.py --solver_2d cudss --solver_3d cudss
"""

from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from projorg import checkpointsdir, plotsdir, setup_environment, upload_to_cloud

from mtsolve import (MT2D, MT3D, MU0, TensorMesh, TensorMesh3D, geometric_cells,
                     layered_impedance)
from mtsolve.utils.plotting import apply_style, save

CONFIG_FILE = "layered_earth.json"


def rho_phase(Z, freqs):
    return np.abs(Z) ** 2 / (2 * np.pi * freqs * MU0), np.degrees(np.angle(Z))


class LayeredEarth:
    def __init__(self, args):
        self.args = args
        self.freqs = 1.0 / np.asarray(args.periods)
        h = args.dz
        hz = np.concatenate([np.full(int(4000 / h), h), geometric_cells(2 * h, 1.2, 3e5)])
        ha = geometric_cells(h, 1.5, 3e5)
        top = np.concatenate([[0.0], np.cumsum(args.thicknesses)])
        zc = np.cumsum(hz) - hz / 2
        self.sigma = np.asarray(args.conductivities)[np.searchsorted(top, zc, "right") - 1]
        self.mesh2 = TensorMesh(np.full(6, 5e3), hz, ha)
        self.mesh3 = TensorMesh3D(np.full(4, 5e3), np.full(4, 5e3), hz, ha)
        self.path = os.path.join(checkpointsdir(args.experiment), "impedances.npz")

    def train(self):
        a = self.args
        op2 = MT2D(self.mesh2, self.freqs, [0.0], output="impedance", solver=a.solver_2d)
        m2 = np.log(np.repeat(self.sigma, self.mesh2.ny))[None]
        Z2 = op2.impedance(m2)[0, 0, :, 0]
        op3 = MT3D(self.mesh3, self.freqs, [[0.0, 0.0]], self.sigma, solver=a.solver_3d)
        m3 = np.log(np.repeat(self.sigma, self.mesh3.nx * self.mesh3.ny))[None]
        Z3 = op3.impedance(m3)[0, :, 0, 0, 1]
        exact = layered_impedance(a.conductivities, a.thicknesses, self.freqs)
        np.savez(self.path, Z2=Z2, Z3=Z3, exact=exact)

    def load_checkpoint(self):
        if not os.path.isfile(self.path):
            raise ValueError(f"Checkpoint does not exist: {self.path}")
        self.Z = dict(np.load(self.path))

    def visualize(self):
        apply_style()
        T = np.asarray(self.args.periods)
        fig, ax = plt.subplots(1, 2, figsize=(6.5, 2.6))
        for key, style, label in (("exact", "-k", "exact 1-D"), ("Z2", "o", "MT2D"),
                                  ("Z3", "x", "MT3D")):
            rho, phi = rho_phase(self.Z[key], self.freqs)
            ax[0].loglog(T, rho, style, label=label, ms=4)
            ax[1].semilogx(T, phi, style, ms=4)
        ax[0].set(xlabel="period (s)", ylabel="apparent resistivity (ohm m)")
        ax[1].set(xlabel="period (s)", ylabel="phase (degrees)")
        ax[0].legend(frameon=False)
        save(fig, os.path.join(plotsdir(self.args.experiment), "layered_earth.png"))


if __name__ == "__main__":
    args = setup_environment(
        CONFIG_FILE, ignore_arg_list=["experiment_name", "gpu_id", "phase", "upload"],
        sequence_args_and_types=[("conductivities", float), ("thicknesses", float),
                                 ("periods", float)])
    exp = LayeredEarth(args)
    if args.phase == "train":
        exp.train()
    exp.load_checkpoint()
    exp.visualize()
    if args.upload:
        upload_to_cloud(args)
