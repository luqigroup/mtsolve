"""Figure style shared by the example scripts.

Resistivity is drawn on a logarithmic scale in a reversed rainbow, conductors red and
resistors blue, as is usual for magnetotelluric sections and maps; the ``xy`` and ``yx``
components (TE and TM in 2-D) are red and blue.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap, LogNorm
from matplotlib.ticker import NullLocator, ScalarFormatter
from mpl_toolkits.axes_grid1 import make_axes_locatable

CMAP = ListedColormap(plt.cm.turbo_r(np.linspace(0.08, 0.92, 256)))
XY, YX = "#c0392b", "#1f4e9c"
ACCENT = "#d4801f"


def apply_style() -> None:
    plt.rcParams.update({
        "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 7, "axes.linewidth": 0.6, "lines.linewidth": 1.0,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
        "ytick.major.size": 2.5, "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
        "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "ps.fonttype": 42, "axes.unicode_minus": True,
    })


def resistivity_norm(vmin: float, vmax: float) -> LogNorm:
    return LogNorm(vmin=vmin, vmax=vmax)


def colorbar(fig, im, label: str, ax=None, cax=None, ticks=None) -> None:
    """A thin bar beside ``ax`` (or in ``cax``), exactly as tall as the image, ticks and label
    on its outer side; ``ticks`` are printed as plain numbers."""
    if cax is None:
        cax = make_axes_locatable(ax).append_axes("right", size="4%", pad=0.06)
    cb = fig.colorbar(im, cax=cax)
    cb.set_label(label)
    cb.outline.set_linewidth(0.6)
    cb.ax.tick_params(which="both", width=0.6)
    if ticks is not None:
        cb.set_ticks(ticks)
        cb.ax.yaxis.set_major_formatter(ScalarFormatter())
        cb.ax.yaxis.set_minor_locator(NullLocator())


def save(fig, path: str) -> None:
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"Saved to {path}")
