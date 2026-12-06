"""Fig. 1: schematic of the measurement chain (a) and of the pulse sequences (b).

Drawn from the parameters in config_qolab.py; no data input.
Output: figures/fig1_setup.pdf
"""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle
from common import *

fig = plt.figure(figsize=(PAGE_W, 3.3))
gs = fig.add_gridspec(1, 2, width_ratios=(1.12, 1), wspace=0.06)

# ----------------------------------------------------------------- (a) chain
ax = fig.add_subplot(gs[0])
ax.set_xlim(0, 10)
ax.set_ylim(0, 10)
ax.axis("off")
ax.set_title("(a) Measurement chain (schematic)", loc="left")


def box(x, y, w, h, text, fc="white", ec="k", fs=6.6, lw=0.8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.15",
                                fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)


def arrow(x0, y0, x1, y1, c="k", text=None, side=0.15, fs=6.0, ha="left"):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=c, lw=0.9, shrinkA=0, shrinkB=0, mutation_scale=7))
    if text:
        ax.text((x0 + x1) / 2 + side, (y0 + y1) / 2, text, fontsize=fs, color=c, ha=ha, va="center")


box(0.2, 8.45, 3.4, 1.15, "QUA program\n(Python / Jupyter)", fc="#eef2f8")
box(4.4, 8.45, 3.0, 1.15, "IQCC cloud queue\n(qolab backend)", fc="#eef2f8")
arrow(3.6, 9.02, 4.4, 9.02)
ax.add_patch(Rectangle((0.1, 4.95), 9.8, 3.05, fc="#f6f6f6", ec="0.4", lw=0.7, ls="--"))
ax.text(0.25, 7.72, "OPX1000 controller (Quantum Machines)", fontsize=6.6, va="center")
arrow(5.9, 8.45, 5.9, 8.0)
box(0.35, 5.25, 2.55, 1.95, "Flux (LF out)\nDC offset\n0.69 V", fc="#fff4df", ec=ALT_C, fs=6.3)
box(3.2, 5.25, 2.8, 1.95, "XY (MW out 2)\nLO 5.200 GHz\n+ IF 53.6 MHz", fc="#fde9e7", ec=FIT_C, fs=6.3)
box(6.3, 5.25, 3.4, 1.95, "Readout (MW in/out 1)\nLO 6.150 GHz\n$-$ IF 233.8 MHz\n1.5 $\\mu$s, demod. $I,Q$", fc="#e6edf8", ec=DATA_C, fs=6.3)
ax.add_patch(Rectangle((0.1, 0.1), 9.8, 4.45, fc="#f3f8fc", ec="0.4", lw=0.7))
ax.text(0.25, 0.42, "dilution refrigerator", fontsize=6.4, va="center", style="italic")
# flux line
ax.plot([1.6, 1.6, 3.5], [5.25, 1.4, 1.4], color=ALT_C, lw=0.9)
ax.text(1.7, 3.0, "flux", fontsize=6.0, color=ALT_C)
# XY drive line
arrow(4.6, 5.25, 4.6, 1.95, c=FIT_C, text="XY drive", side=0.1)
# transmon
ax.add_patch(Rectangle((3.5, 1.0), 0.8, 0.8, fc="#ffd9d4", ec="k", lw=0.8))
ax.add_patch(Rectangle((4.9, 1.0), 0.8, 0.8, fc="#ffd9d4", ec="k", lw=0.8))
ax.plot([4.3, 4.9], [1.4, 1.4], "k", lw=0.8)
ax.plot([4.5, 4.7], [1.28, 1.52], "k", lw=1.2)
ax.plot([4.5, 4.7], [1.52, 1.28], "k", lw=1.2)
ax.text(4.6, 0.62, "transmon Q1, $f_q\\approx$5.25 GHz", fontsize=6.0, ha="center")
# feedline + probe + resonator
ax.plot([6.6, 9.05, 9.05], [3.2, 3.2, 3.65], color=DATA_C, lw=1.8)
arrow(6.9, 5.25, 6.9, 3.25, c=DATA_C, text="probe", side=0.1)
ax.text(7.7, 3.32, "feedline", fontsize=6.0, color=DATA_C)
ax.plot([7.4, 7.4, 7.65, 7.65, 7.9, 7.9, 8.15, 8.15], [3.15, 2.5, 2.5, 3.0, 3.0, 2.5, 2.5, 2.1], color=DATA_C, lw=1.0)
ax.text(8.25, 2.45, "resonator\n5.916 GHz", fontsize=6.0, color=DATA_C, va="center")
ax.plot([5.7, 8.15], [1.6, 2.1], color="0.3", lw=0.8)
box(8.35, 3.65, 1.4, 0.65, "amplifiers", fs=6.0)
arrow(9.05, 4.3, 9.05, 5.25, c=DATA_C)

# ----------------------------------------------------------------- (b) sequences
bx = fig.add_subplot(gs[1])
bx.set_xlim(-3.1, 10.2)
bx.set_ylim(-0.6, 8.6)
bx.axis("off")
bx.set_title("(b) Pulse sequences (not to scale)", loc="left")
rows = ["Qubit spec.", "Rabi / chevron", "Single shot", r"$N\times\pi$ train",
        r"$T_1$", r"Ramsey $T_2^*$", r"Echo $T_2$"]
H = 0.55


def pulse(x, y, w, lab, c=FIT_C, h=H):
    bx.add_patch(Rectangle((x, y), w, h, fc=c, ec="none", alpha=0.85))
    if lab:
        bx.text(x + w / 2, y + h + 0.08, lab, ha="center", va="bottom", fontsize=6.0)


def readout(x, y):
    bx.add_patch(Rectangle((x, y), 1.4, H, fc=DATA_C, ec="none", alpha=0.85))
    bx.text(x + 0.7, y + H / 2, "RO", color="w", ha="center", va="center", fontsize=5.8, weight="bold")


def gap(x0, x1, y, lab):
    bx.annotate("", xy=(x1, y + H / 2), xytext=(x0, y + H / 2),
                arrowprops=dict(arrowstyle="<->", lw=0.6, color="0.3", shrinkA=0, shrinkB=0, mutation_scale=5))
    bx.text((x0 + x1) / 2, y + H / 2 + 0.1, lab, ha="center", va="bottom", fontsize=6.0)


for i, name in enumerate(rows):
    y = 7.6 - 1.2 * i
    bx.text(-0.3, y + H / 2, name, ha="right", va="center", fontsize=6.8)
    bx.plot([0, 10], [y, y], color="0.75", lw=0.5)
    if i == 0:
        pulse(0.1, y, 5.0, r"20 $\mu$s saturation, swept $f_d$", h=0.35)
        readout(5.4, y)
    elif i == 1:
        pulse(0.1, y, 2.2, r"duration $t$ (and $f_d$)")
        readout(2.6, y)
    elif i == 2:
        readout(0.1, y)
        bx.text(1.75, y + H / 2, "wait", fontsize=6.0, va="center")
        pulse(2.6, y, 1.0, r"$\pi$")
        readout(3.9, y)
    elif i == 3:
        for k in range(4):
            pulse(0.1 + 0.75 * k, y, 0.65, r"$\pi$")
        bx.text(3.15, y + H / 2, r"$\cdots N$", fontsize=6.2, va="center")
        readout(4.1, y)
    elif i == 4:
        pulse(0.1, y, 0.8, r"$\pi$")
        gap(0.9, 4.2, y, r"$\tau$")
        readout(4.3, y)
    elif i == 5:
        pulse(0.1, y, 0.45, r"$\pi/2$")
        gap(0.55, 3.7, y, r"$\tau$")
        pulse(3.8, y, 0.45, r"$\pi/2_{\,\phi}$")
        readout(4.5, y)
        bx.text(6.1, y + H / 2, r"phase $\phi=2\pi\delta_v\tau$", fontsize=6.0, va="center")
    elif i == 6:
        pulse(0.1, y, 0.45, r"$\pi/2$")
        gap(0.55, 2.15, y, r"$\tau/2$")
        pulse(2.2, y, 0.8, r"$\pi$")
        gap(3.05, 4.65, y, r"$\tau/2$")
        pulse(4.7, y, 0.45, r"$\pi/2$")
        readout(5.4, y)
bx.text(-3.0, -0.45, r"Red: drive; blue: readout (RO). Each shot ends with a 200–400 $\mu$s wait.",
        fontsize=6.0, color="0.3")
save(fig, "fig1_setup")
