"""Shared academic figure style (English only, serif, restrained palette, 300 dpi)."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

W = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(W, "../figs")
os.makedirs(OUT, exist_ok=True)

# Print sizes (inches). Figures are placed in the PDF at these physical sizes so 8-9 pt text matches body text.
COL1 = 3.5    # single column
COL15 = 5.0   # 1.5 column
COL2 = 7.0    # full text width

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Nimbus Roman", "Liberation Serif", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.5,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "legend.frameon": False,
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "lines.linewidth": 1.0,
    "lines.markersize": 4,
    "patch.linewidth": 0.6,
    "hatch.linewidth": 0.5,
    "errorbar.capsize": 2.5,
    "axes.grid": False,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03,
    "savefig.facecolor": "white",
    "axes.unicode_minus": True,
})

# Restrained, colour-blind-safe palette. Grays for baselines / original reward, blues for the modified reward.
K = "black"
G1, G2, G3, G4 = "0.25", "0.50", "0.72", "0.88"
BLUE_D, BLUE_L = "#2166ac", "#92c5de"
RED = "#b2182b"
ARM = {  # fill colour, hatch
    "F": ("white", ""), "B0": ("0.15", ""),
    "A": (G3, ""), "B": (G2, ""), "Ap": (BLUE_L, ""), "C": (BLUE_D, ""), "D": (BLUE_L, "////"),
}
ARM_NAME = {"F": "Fix6 only (F)", "B0": "Original B (B0)", "A": "A", "Ap": "A\u2032", "B": "B", "C": "C", "D": "D"}


def panel(ax, letter, x=-0.14, y=1.04):
    ax.text(x, y, f"({letter})", transform=ax.transAxes, fontweight="bold", fontsize=9, va="bottom", ha="left")


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.pdf")
    fig.savefig(f"{OUT}/{name}.png")
    plt.close(fig)
    print("fig", name)
