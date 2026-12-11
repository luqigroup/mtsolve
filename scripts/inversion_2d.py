"""A 2-D inversion with the MT2D layer: two blocks in a 100 ohm m half-space, noisy apparent
resistivity and phase, and L-BFGS on the misfit plus a smoothness penalty.

Config: inversion_2d.json

    python scripts/inversion_2d.py
    python scripts/inversion_2d.py --solver cudss
"""

from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from projorg import checkpointsdir, plotsdir, setup_environment, upload_to_cloud

from mtsolve import MT2D, padded_mesh
from mtsolve.utils.plotting import apply_style, save

CONFIG_FILE = "inversion_2d.json"


class Inversion2D:
    def __init__(self, args):
        self.args = args
        self.mesh = padded_mesh(core_width=20e3, core_depth=8e3, dy=500.0, dz0=100.0,
                                dz_growth=1.15, pad_width=2e5, depth=2e5, air_height=2e5)
        stations = np.linspace(-9e3, 9e3, args.n_stations)
        self.op = MT2D(self.mesh, 1.0 / np.asarray(args.periods), stations,
                       solver=args.solver)
        y, z = np.meshgrid(self.mesh.y_centers, self.mesh.z_centers)
        sigma = np.full(y.shape, 0.01)
        sigma[(y > -5e3) & (y < -1e3) & (z > 1e3) & (z < 3.5e3)] = 0.5
        sigma[(y > 2e3) & (y < 6e3) & (z > 1.5e3) & (z < 4e3)] = 0.001
        self.truth = np.log(sigma).ravel()
        self.path = os.path.join(checkpointsdir(args.experiment), "inversion.npz")

    def _penalty(self, m):
        img = m.reshape(self.mesh.nz, self.mesh.ny)
        return (img.diff(dim=0) ** 2).sum() + (img.diff(dim=1) ** 2).sum()

    def train(self):
        a = self.args
        rng = np.random.default_rng(a.seed)
        sd = np.array([a.noise_logrho, a.noise_phase])
        clean = self.op(torch.from_numpy(self.truth)).numpy()
        observed = torch.from_numpy(clean + sd * rng.standard_normal(clean.shape))
        sd = torch.from_numpy(sd)
        m = torch.full((self.mesh.n_cells,), np.log(0.01), dtype=torch.float64,
                       requires_grad=True)
        opt = torch.optim.LBFGS([m], max_iter=a.n_iters, line_search_fn="strong_wolfe")
        history = []

        def closure():
            opt.zero_grad()
            misfit = 0.5 * (((self.op(m) - observed) / sd) ** 2).sum()
            loss = misfit + a.smoothing * self._penalty(m)
            loss.backward()
            history.append(misfit.item() / observed.numel())
            return loss

        opt.step(closure)
        np.savez(self.path, recovered=m.detach().numpy(), history=np.array(history))

    def load_checkpoint(self):
        if not os.path.isfile(self.path):
            raise ValueError(f"Checkpoint does not exist: {self.path}")
        self.result = dict(np.load(self.path))

    def visualize(self):
        apply_style()
        mesh = self.mesh
        j = np.flatnonzero(np.abs(mesh.y_centers) < 10e3)
        k = np.flatnonzero(mesh.z_centers < 8e3)
        y = mesh.y_nodes[j[0]:j[-1] + 2] / 1e3
        z = mesh.z_nodes[k[0]:k[-1] + 2] / 1e3
        fig, ax = plt.subplots(1, 3, figsize=(9.5, 2.6), layout="constrained",
                               width_ratios=[1, 1, 0.8])
        for i, (m, title) in enumerate(((self.truth, "truth"),
                                        (self.result["recovered"], "recovered"))):
            img = -m.reshape(mesh.nz, mesh.ny)[np.ix_(k, j)] / np.log(10)
            im = ax[i].pcolormesh(y, z, img, cmap="viridis_r", vmin=0, vmax=3)
            ax[i].invert_yaxis()
            ax[i].set(title=title, xlabel="distance (km)")
        ax[0].set_ylabel("depth (km)")
        fig.colorbar(im, ax=ax[1], label="log10 resistivity (ohm m)")
        ax[2].semilogy(self.result["history"])
        ax[2].axhline(1.0, ls="--", c="gray")
        ax[2].set(xlabel="evaluation", ylabel="misfit per datum")
        save(fig, os.path.join(plotsdir(self.args.experiment), "inversion_2d.png"))

if __name__ == "__main__":
    args = setup_environment(
        CONFIG_FILE, ignore_arg_list=["experiment_name", "gpu_id", "phase", "upload"],
        sequence_args_and_types=[("periods", float)])
    exp = Inversion2D(args)
    if args.phase == "train":
        exp.train()
    exp.load_checkpoint()
    exp.visualize()
    if args.upload:
        upload_to_cloud(args)
