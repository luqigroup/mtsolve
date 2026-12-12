"""Run time of the solvers on one GPU: a roofline of the 3-D BiCGStab iteration, its time
against size, and the time of a 2-D misfit gradient with SuperLU (one CPU core) and cuDSS.

``fp64_peak`` (GFLOP/s) and ``bandwidth_peak`` (GB/s) are the card's datasheet values; the
defaults are those of an RTX 2000 Ada.

Config: benchmark.json

    MTSOLVE_GPULIBS=/path/to/gpulibs python scripts/benchmark.py
"""

from __future__ import annotations

import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from projorg import checkpointsdir, plotsdir, setup_environment, upload_to_cloud

from mtsolve import MT2D, MT3D, TensorMesh3D, padded_mesh
from mtsolve.solvers.krylov import BiCGStab
from mtsolve.utils.plotting import ACCENT, YX, apply_style, save

CONFIG_FILE = "benchmark.json"
K = 2


def traffic(nnz_per_row: float) -> tuple[float, float]:
    """Bytes and flops per unknown of one iteration with ``K`` right-hand sides, counted
    from the kernels of :class:`BiCGStab`: per product, a 16-byte value and a 4-byte index per
    nonzero, a 4-byte row pointer and 32 bytes per right-hand side; in the fused vector
    kernels, 23 reads and writes of 16 bytes per right-hand side and two of the 16-byte
    Jacobi weights; 8 flops per nonzero and right-hand side per product, 96 per right-hand
    side in the vector kernels."""
    product = 20 * nnz_per_row + 4 + 32 * K
    return 2 * product + 23 * 16 * K + 2 * 16, 2 * 8 * nnz_per_row * K + 96 * K


def gpu_time(fn, repeat: int = 1) -> float:
    fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(repeat):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / repeat


class Benchmark:
    def __init__(self, args):
        self.args = args
        self.rng = np.random.default_rng(args.seed)
        self.path = os.path.join(checkpointsdir(args.experiment), "benchmark.json")

    def copy_bandwidth(self) -> float:
        a = torch.randn(2**26, dtype=torch.complex128, device="cuda")
        b = torch.empty_like(a)
        t = gpu_time(lambda: b.copy_(a), repeat=20)
        return 2 * a.numel() * 16 / t / 1e9

    def iteration_3d(self, n: int) -> dict:
        h = np.full(n, 500.0)
        mesh = TensorMesh3D(h, h, h, np.full(n // 4, 500.0))
        op = MT3D(mesh, [1.0], [[0.0, 0.0]], np.full(mesh.nz, 0.01), solver="bicgstab")
        A = op.matrix(np.full(mesh.n_cells, np.log(0.01)), 2 * np.pi)
        solver = BiCGStab(A, "cuda", rtol=0.0, max_iter=self.args.iterations)
        rhs = self.rng.standard_normal((A.shape[0], K)) + 0j

        def run():
            try:
                solver.solve(rhs)
            except RuntimeError:
                pass

        sec = gpu_time(run) / self.args.iterations
        return dict(unknowns=A.shape[0], nnz=A.nnz, seconds=sec)

    def gradient_2d(self, dy: float) -> dict:
        mesh = padded_mesh(core_width=40e3, core_depth=20e3, dy=dy, dz0=dy / 5, dz_growth=1.05)
        freqs = np.logspace(2, -3, self.args.n_periods)
        stations = np.linspace(-18e3, 18e3, 37)
        m = np.full((1, mesh.n_cells), np.log(0.01))
        row = dict(cells=mesh.n_cells)
        for solver in ("superlu", "cudss"):
            op = MT2D(mesh, freqs, stations, solver=solver, workers=1)
            observed = np.zeros(op.data_shape)
            run = lambda: op.misfit(m, observed, 1.0, grad=True)
            row[solver] = gpu_time(run)
        return row

    def train(self):
        a = self.args
        out = dict(copy_GBps=self.copy_bandwidth(), iteration_3d=[], gradient_2d=[])
        for n in a.sizes_3d:
            out["iteration_3d"].append(self.iteration_3d(n))
            print(out["iteration_3d"][-1], flush=True)
            torch.cuda.empty_cache()
        for dy in a.dy_2d:
            out["gradient_2d"].append(self.gradient_2d(dy))
            print(out["gradient_2d"][-1], flush=True)
        json.dump(out, open(self.path, "w"), indent=1)

    def load_checkpoint(self):
        if not os.path.isfile(self.path):
            raise ValueError(f"Checkpoint does not exist: {self.path}")
        self.result = json.load(open(self.path))

    def visualize(self):
        apply_style()
        a, r = self.args, self.result
        rows = r["iteration_3d"]
        n = np.array([x["unknowns"] for x in rows], float)
        sec = np.array([x["seconds"] for x in rows])
        bytes_, flops = np.array([traffic(x["nnz"] / x["unknowns"]) for x in rows]).T
        intensity, gflops = flops / bytes_, flops * n / sec / 1e9
        fig, ax = plt.subplots(1, 3, figsize=(6.5, 1.9), layout="constrained")
        ai = np.logspace(-2, 1, 200)
        ax[0].loglog(ai, np.minimum(a.fp64_peak, a.bandwidth_peak * ai), c="k", label="GPU peak")
        ax[0].loglog(intensity[-1:], gflops[-1:], "o", c=ACCENT, ms=4, label="BiCGStab")
        ax[0].set(xlabel="flop per byte", ylabel="GFLOP/s")
        ax[0].legend(frameon=False, loc="lower right")
        ax[1].loglog(n, 1e3 * sec, "o-", c=ACCENT, ms=3, label="measured")
        ax[1].loglog(n, 1e3 * sec[-1] * n / n[-1], c="k", ls=":", label="linear")
        ax[1].set(xlabel="3-D unknowns", ylabel="ms per iteration")
        ax[1].legend(frameon=False)
        g = r["gradient_2d"]
        cells = [x["cells"] for x in g]
        ax[2].loglog(cells, [x["superlu"] for x in g], "o-", c=YX, ms=3, label="SuperLU, CPU")
        ax[2].loglog(cells, [x["cudss"] for x in g], "o-", c=ACCENT, ms=3, label="cuDSS, GPU")
        ax[2].set(xlabel="2-D cells", ylabel="seconds per gradient", xticks=[1e4, 3e4],
                  xticklabels=["10k", "30k"])
        ax[2].legend(frameon=False)
        save(fig, os.path.join(plotsdir(a.experiment), "benchmark.png"))
        with open(os.path.join(plotsdir(a.experiment), "benchmark.txt"), "w") as f:
            f.write(f"copy bandwidth {r['copy_GBps']:.0f} GB/s\n")
            for x, b, gf in zip(rows, bytes_ * n / sec / 1e9, gflops):
                f.write(f"3-D {x['unknowns']} unknowns: {1e3 * x['seconds']:.2f} ms, "
                        f"{b:.0f} GB/s, {gf:.1f} GFLOP/s\n")
            for x in g:
                f.write(f"2-D {x['cells']} cells: SuperLU {x['superlu']:.2f} s, "
                        f"cuDSS {x['cudss']:.2f} s\n")


if __name__ == "__main__":
    args = setup_environment(
        CONFIG_FILE, ignore_arg_list=["experiment_name", "gpu_id", "phase", "upload"],
        sequence_args_and_types=[("sizes_3d", int), ("dy_2d", float)])
    exp = Benchmark(args)
    if args.phase == "train":
        exp.train()
    exp.load_checkpoint()
    exp.visualize()
    if args.upload:
        upload_to_cloud(args)
