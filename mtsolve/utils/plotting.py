"""Figure style shared by the example scripts."""

from __future__ import annotations

import matplotlib.pyplot as plt


def apply_style() -> None:
    plt.rcParams.update({
        "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "ps.fonttype": 42, "axes.unicode_minus": False,
    })


def save(fig, path: str) -> None:
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved to {path}")
