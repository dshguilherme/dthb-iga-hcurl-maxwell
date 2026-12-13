"""Generate Graphical Abstract (>= 1328x531 px at 300 dpi, Okabe-Ito palette) for Paper 10."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

PAPER_DIR = Path(__file__).resolve().parent.parent
GEN_DIR = PAPER_DIR / "generated"


def main() -> None:
    b2 = json.loads((GEN_DIR / "bench2_results.json").read_text(encoding="utf-8"))
    b4 = json.loads((GEN_DIR / "bench4_results.json").read_text(encoding="utf-8"))

    # Okabe-Ito colorblind-safe palette
    OI_BLUE = "#0072B2"
    OI_ORANGE = "#D55E00"
    OI_GREEN = "#009E73"
    OI_PURPLE = "#CC79A7"
    OI_SKY = "#56B4E9"
    OI_AMBER = "#E69F00"
    DARK = "#1E293B"

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 9.0,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })

    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.65), dpi=300)

    # Panel 1: Branched Cell-Component Poset & Singular Tip Collar
    ax = axes[0]
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    for g in np.linspace(0, 1, 7):
        ax.axvline(g, color="#e2e8f0", lw=0.7)
        ax.axhline(g, color="#e2e8f0", lw=0.7)
    # Split cells left of tip
    for cx in range(3):
        ax.add_patch(mpatches.Rectangle((cx / 6, 3 / 6), 1 / 6, 0.035, facecolor="#dbeafe", edgecolor="none"))
        ax.add_patch(mpatches.Rectangle((cx / 6, 3 / 6 + 0.035), 1 / 6, 1 / 6 - 0.035, facecolor="#ffedd5", edgecolor="none"))
    ax.add_patch(mpatches.Rectangle((3 / 6, 3 / 6), 1 / 6, 1 / 6, facecolor="#fef3c7", edgecolor=OI_AMBER, lw=1.2))
    ax.add_patch(mpatches.Circle((0.54, 0.535), 0.14, facecolor="none", edgecolor=OI_ORANGE, lw=1.3, ls="--"))
    ax.plot([0.0, 0.50], [0.535, 0.535], color=OI_BLUE, lw=2.6)
    ax.scatter([0.54], [0.535], color=OI_ORANGE, s=30, zorder=5)
    ax.text(0.25, 0.72, "Sheet $+1$", fontsize=7.5, color=OI_ORANGE, fontweight="bold", ha="center")
    ax.text(0.25, 0.36, "Sheet $-1$", fontsize=7.5, color=OI_BLUE, fontweight="bold", ha="center")
    ax.text(0.55, 0.80, "Tip collar\n$r^{-1/2}$", fontsize=7.0, color=DARK, ha="center")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("1. Branched D-THB Poset", fontsize=8.8, fontweight="bold", color=DARK)

    # Panel 2: Coupled Cochain CMR & Sliver Conditioning
    ax = axes[1]
    for n, col, mk in [(4, OI_BLUE, "o"), (10, OI_GREEN, "^")]:
        sub = [r for r in b4["conditioning"] if r["p"] == 2 and r["n"] == n]
        ax.loglog([r["eps"] for r in sub], [r["k_cc"] for r in sub], color=col, marker=mk, lw=1.6, ms=4.5, label=f"Coupled CMR ($n={n}$)")
        if n == 10:
            ax.loglog([r["eps"] for r in sub], [r["k_raw"] for r in sub], color=OI_ORANGE, marker="x", ls="--", lw=1.4, label="Raw sliver")
    ax.invert_xaxis()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xlabel("Cut fraction $\\vartheta$", fontsize=7.8)
    ax.set_ylabel("Condition number $\\kappa$", fontsize=7.8)
    ax.tick_params(labelsize=7.0)
    ax.grid(True, which="both", ls=":", alpha=0.45)
    ax.legend(loc="center left", fontsize=6.4, frameon=True, framealpha=0.92)
    ax.set_title("2. Coupled Cochain CMR", fontsize=8.8, fontweight="bold", color=DARK)

    # Panel 3: DtN Gradient Escape & Zero-Spurious Modes
    ax = axes[2]
    d_p2 = [r for r in b2["disk"]["rows"] if r["p"] == 2 and r["grad_min"] is not None]
    c_p2 = [r for r in b2["coaxial"]["rows"] if r["p"] == 2]
    ax.loglog([r["h"] for r in d_p2], [r["grad_min"] for r in d_p2], "o-", color=OI_ORANGE, lw=1.6, ms=4.5, label="Non-TEM $\\Omega(h^{-1/2})$")
    ax.loglog([r["h"] for r in c_p2], [r["w_tem"] for r in c_p2], "^--", color=OI_GREEN, lw=1.6, ms=4.5, label="TEM $O(h^{2p-1})$")
    ax.invert_xaxis()
    ax.set_xticks([1.0 / 12, 1.0 / 16, 1.0 / 24, 1.0 / 32])
    ax.set_xticklabels(["1/12", "1/16", "1/24", "1/32"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xlabel("Mesh size $h$", fontsize=7.8)
    ax.set_ylabel("Eigenvalue", fontsize=7.8)
    ax.tick_params(labelsize=7.0)
    ax.grid(True, which="both", ls=":", alpha=0.45)
    ax.legend(loc="center left", fontsize=6.4, frameon=True, framealpha=0.92)
    ax.set_title("3. Spurious-Free Maxwell", fontsize=8.8, fontweight="bold", color=DARK)

    fig.tight_layout(pad=0.6)
    fig.savefig(PAPER_DIR / "graphical_abstract.png", dpi=300)
    fig.savefig(PAPER_DIR / "graphical_abstract.pdf")
    plt.close(fig)
    print("Saved graphical_abstract.png and .pdf")


if __name__ == "__main__":
    main()
