"""Shared plotting style, paths and fit helpers for all analysis scripts."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

# Physical constants and hardware settings taken from config_qolab.py
LO_XY_GHZ = 5.200      # upconverter frequency of the Q1.xy port
LO_RO_GHZ = 6.150      # up/down-converter frequency of the readout port
H_OVER_KB_K_PER_GHZ = 0.0479924  # h*f/kB in kelvin for f = 1 GHz

COL_W = 3.40   # single column width, inches (REVTeX)
PAGE_W = 7.05  # double column width, inches

DATA_C = "#1f4e9c"   # data markers (dark blue)
FIT_C = "#c0392b"    # fits (red)
ALT_C = "#e08e0b"    # second dataset (orange)
GREY = "0.45"

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.5,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8.5,
    "legend.fontsize": 7.2,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "axes.linewidth": 0.7,
    "lines.linewidth": 1.1,
    "lines.markersize": 3.2,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "mathtext.fontset": "dejavuserif",
})


def fit_report(name, popt, pcov, names):
    err = np.sqrt(np.diag(pcov))
    print(f"--- {name}")
    for n, v, e in zip(names, popt, err):
        print(f"   {n:>10s} = {v:.6g} +- {e:.2g}")
    return err


def data_fit_resid(fig, gs_cell, height_ratios=(3, 1)):
    """Return (main_ax, resid_ax) stacked in one gridspec cell."""
    sub = gs_cell.subgridspec(2, 1, height_ratios=height_ratios, hspace=0.06)
    ax = fig.add_subplot(sub[0])
    axr = fig.add_subplot(sub[1], sharex=ax)
    plt.setp(ax.get_xticklabels(), visible=False)
    axr.axhline(0, color="k", lw=0.6)
    return ax, axr


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png", dpi=200)
    plt.close(fig)
    print(f"saved figures/{name}.pdf")
