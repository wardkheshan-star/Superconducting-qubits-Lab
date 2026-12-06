"""Section 4: T1, Ramsey T2*, Hahn-echo T2 (Fig. 7), Ramsey batch phases (Fig. 8), timescales (Fig. 9). 1 Dec 2026.

Inputs : data/section4/part1_T1_raw.npz, part2_ramsey_raw.npz, part3_echo_raw.npz
         (averaged I, Q per delay and one idle / pi reference pair per acquisition batch)
Outputs: figures/fig7_coherence.pdf, fig8_ramsey_phase.pdf, fig9_timescales.pdf, printed fit values
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from common import *

S4 = DATA / "section4"


def population(name):
    """Map averaged IQ points onto the line between the idle and pi references of their batch."""
    d = np.load(S4 / f"{name}_raw.npz")
    z = d["I"] + 1j * d["Q"]
    zr = d["I_ref"] + 1j * d["Q_ref"]
    g, e = zr[0::2], zr[1::2]
    P, batch, k = [], [], 0
    for b, n in enumerate(d["batch_sizes"]):
        zz = z[k:k + n]
        P += list(np.real((zz - g[b]) * np.conj(e[b] - g[b])) / abs(e[b] - g[b]) ** 2)
        batch += [b] * n
        k += n
    return d["tau_ns"] / 1e3, np.array(P), np.array(batch)


t1, y1, _ = population("part1_T1")
tr, yr, br = population("part2_ramsey")
te, ye, _ = population("part3_echo")
DELTA_V = 1.0   # MHz, virtual detuning of the Ramsey sequence

expd = lambda t, A, T, C: A * np.exp(-t / T) + C


def fit(f, x, y, p0):
    p, c = curve_fit(f, x, y, p0=p0, maxfev=20000)
    r = y - f(x, *p)
    return p, np.sqrt(np.diag(c)), r


p1, e1, r1 = fit(expd, t1, y1, [1, 60, 0])


def ramsey(beta):
    return lambda t, a, b, f, T, C: np.exp(-(t / T) ** beta) * (a * np.cos(2 * np.pi * f * t) + b * np.sin(2 * np.pi * f * t)) + C


R = {b: fit(ramsey(b), tr, yr, [0.4, 0.1, 1.284, 10, 0.5]) for b in (1, 2)}
pE, eE, rE = fit(expd, te, ye, [-0.5, 20, 0.5])
T1, T1e = p1[1], e1[1]
T2sE, T2sEe = R[1][0][3], R[1][1][3]
T2sG, T2sGe = R[2][0][3], R[2][1][3]
ffr, ffre = R[2][0][2], R[2][1][2]
T2, T2e = pE[1], eE[1]
nn = lambda r: np.corrcoef(r[:-1], r[1:])[0, 1]
print(f"T1 = {T1:.2f} +- {T1e:.2f} us, A = {p1[0]:.3f}, floor {p1[2]:.3f} +- {e1[2]:.3f}, resid rms {r1.std():.3f}, lag-1 corr {nn(r1):+.2f}")
for b in (1, 2):
    p, e, r = R[b]
    print(f"Ramsey beta={b}: T2* = {p[3]:.2f} +- {e[3]:.2f} us, f = {p[2]:.4f} +- {e[2]:.4f} MHz, amp {np.hypot(p[0],p[1]):.3f},"
          f" SSR = {np.sum(r**2):.4f}, lag-1 corr {nn(r):+.2f}")
print(f"Echo T2 = {T2:.2f} +- {T2e:.2f} us, plateau {pE[2]:.3f}, start {pE[0]+pE[2]:.3f}, resid rms {rE.std():.3f}, lag-1 corr {nn(rE):+.2f}")
Tphi = 1 / (1 / T2 - 1 / (2 * T1))
dTphi = Tphi**2 * np.hypot(T2e / T2**2, T1e / (2 * T1**2))
print(f"T_phi = {Tphi:.1f} +- {dTphi:.1f} us")
print(f"T2/2T1 = {T2/(2*T1):.3f}; T_phi = {Tphi:.1f} us; T2/T2*(Gauss) = {T2/T2sG:.2f} +- {T2/T2sG*np.hypot(T2e/T2, T2sGe/T2sG):.2f};"
      f" T2/T2*(exp) = {T2/T2sE:.2f}")
print(f"predicted Rabi envelope tau_R = 1/(3/4T1 + 1/2Tphi) = {1/(3/(4*T1)+1/(2*Tphi)):.1f} us")
# Ramsey detuning: f_fr = |delta_v - Delta|, Delta = f_q - f_drive
for s in (+1, -1):
    Dl = DELTA_V - s * ffr
    print(f"   branch {s:+d}: Delta = {Dl:+.4f} MHz -> f_q = {53.565521 + Dl:.4f} MHz IF (or mirror {53.565521 - Dl:.4f})")

# --------- per-batch phase of the Ramsey fringe (global Gaussian fit, one phase offset per batch)
pG = R[2][0]
A0, ph0 = np.hypot(pG[0], pG[1]), np.arctan2(-pG[1], pG[0])
nb = br.max() + 1
dph, dphe, tmid = [], [], []
for b in range(nb):
    m = br == b
    if m.sum() < 5:
        continue
    g = lambda t, dp: pG[4] + A0 * np.exp(-(t / pG[3]) ** 2) * np.cos(2 * np.pi * pG[2] * t + ph0 + dp)
    q, cq = curve_fit(g, tr[m], yr[m], p0=[0])
    rr = yr[m] - g(tr[m], *q)
    dph.append((q[0] + np.pi) % (2 * np.pi) - np.pi)
    dphe.append(np.sqrt(cq[0, 0]))
    tmid.append(tr[m].mean())
dph, dphe, tmid = map(np.array, (dph, dphe, tmid))
dfreq = dph / (2 * np.pi * tmid) * 1e3   # kHz
ok = dphe < 0.5
print("Ramsey batch phases (rad):", np.round(dph, 2))
print("   implied frequency offsets (kHz):", np.round(dfreq[ok], 1), " std", np.std(dfreq[ok][1:]).round(1))
# global fit allowing one phase per batch
def ramsey_batch(t, *q):
    a, f, T, C = q[:4]
    phs = np.array(q[4:])
    return C + a * np.exp(-(t / T) ** 2) * np.cos(2 * np.pi * f * t + phs[br])
q0 = [A0, pG[2], pG[3], pG[4]] + list(ph0 + np.r_[dph, np.zeros(nb - len(dph))])
qb, cb = curve_fit(ramsey_batch, tr, yr, p0=q0, maxfev=50000)
rb = yr - ramsey_batch(tr, *qb)
print(f"   per-batch model: {len(qb)} parameters ({len(qb)-4} phases + 4 shared), nu = {len(tr)-len(qb)}")
print(f"   with per-batch phases: T2* = {qb[2]:.2f} +- {np.sqrt(cb[2,2]):.2f} us, f = {qb[1]:.4f} MHz, SSR {np.sum(rb**2):.3f}"
      f" (vs {np.sum(R[2][2]**2):.3f}), lag-1 corr {nn(rb):+.2f}")
T2s_batch = qb[2]
# stability test: free phases only for batches where the fringe is resolved (phase error < 0.6 rad), late phases fixed
free = np.zeros(nb, bool)
free[:len(dphe)] = dphe < 0.6
nfree = int(free.sum())
def ramsey_batch_fixed(t, *q):
    a, f, T, C = q[:4]
    phs = np.full(nb, ph0)
    phs[free] = q[4:]
    return C + a * np.exp(-(t / T) ** 2) * np.cos(2 * np.pi * f * t + phs[br])
q0f = [A0, pG[2], pG[3], pG[4]] + list(ph0 + dph[free[:len(dph)]])
qf, cf = curve_fit(ramsey_batch_fixed, tr, yr, p0=q0f, maxfev=50000)
rf_ = yr - ramsey_batch_fixed(tr, *qf)
print(f"   late phases fixed ({nfree} free phases, {len(qf)} parameters, nu = {len(tr)-len(qf)}): T2* = {qf[2]:.2f} +- {np.sqrt(cf[2,2]):.2f} us,"
      f" f = {qf[1]:.4f} MHz, SSR {np.sum(rf_**2):.3f}; envelope at 40 us for T2* = 15 us: {np.exp(-(40/15)**2):.2e}")

# ------------------------------------------------------------------ Fig. 7
fig = plt.figure(figsize=(PAGE_W, 2.75))
gs = fig.add_gridspec(1, 3, wspace=0.22, width_ratios=(1, 1.25, 1))
panels = [
    (t1, y1, lambda t: expd(t, *p1), rf"$T_1$ = {T1:.1f} $\pm$ {T1e:.1f} $\mu$s",
     r"(a) Relaxation: $\pi$–$\tau$–readout", r"delay $\tau$ ($\mu$s)"),
    (tr, yr, lambda t: ramsey(2)(t, *R[2][0]), rf"$T_2^*$ = {T2sG:.1f} $\pm$ {T2sGe:.1f} $\mu$s (Gaussian)",
     r"(b) Ramsey: $\pi/2$–$\tau$–$\pi/2$, $\delta_v$ = 1 MHz", r"free evolution $\tau$ ($\mu$s)"),
    (te, ye, lambda t: expd(t, *pE), rf"$T_2$ = {T2:.1f} $\pm$ {T2e:.1f} $\mu$s",
     r"(c) Echo: $\pi/2$–$\tau/2$–$\pi$–$\tau/2$–$\pi/2$", r"total free evolution $\tau$ ($\mu$s)")]
for k, (x, y, f, lab, title, xl) in enumerate(panels):
    ax, axr = data_fit_resid(fig, gs[k])
    xx = np.linspace(x.min(), x.max(), 4000)
    ms = 1.3 if k == 1 else 2.6
    ax.plot(x, y, "o", color=DATA_C, ms=ms, label="data")
    ax.plot(xx, f(xx), "-", color=FIT_C, lw=0.6 if k == 1 else 1.1, label="fit, " + lab)
    if k == 1:
        for sgn in (1, -1):
            ax.plot(xx, pG[4] + sgn * A0 * np.exp(-(xx / pG[3]) ** 2), "--", color=GREY, lw=0.7)
            pe = R[1][0]
            ax.plot(xx, pe[4] + sgn * np.hypot(pe[0], pe[1]) * np.exp(-xx / pe[3]), ":", color=ALT_C, lw=1.1,
                    label=rf"exponential envelope, {T2sE:.1f} $\mu$s" if sgn == 1 else None)
        ax.set_ylim(-0.62, 1.12)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_title(title, fontsize=7.8)
    if k == 0:
        ax.set_ylabel(r"normalized population $P_1$")
    ax.legend(loc="upper right" if k == 0 else ("lower right" if k == 2 else "lower right"),
              frameon=True, framealpha=0.9, edgecolor="none", fontsize=6.3)
    axr.plot(x, (y - f(x)) * 100, ".", color=DATA_C, ms=1.6 if k == 1 else 2.6)
    if k == 0:
        axr.set_ylabel("resid. (%)")
    axr.set_xlabel(xl)
fig.align_ylabels()
save(fig, "fig7_coherence")

# ------------------------------------------------------------------ Fig. 8: batch phases
fig, ax = plt.subplots(figsize=(COL_W, 2.2))
sel = dphe < 0.6     # beyond ~22 us the fringe has decayed into the noise
ax.errorbar(tmid[sel], dph[sel], dphe[sel], fmt="o", color=DATA_C, ms=3.2, elinewidth=0.8, capsize=1.5, label="per-batch phase offset")
xx = np.linspace(0, 23, 200)
ax.plot(xx, 2 * np.pi * 10e-3 * xx, "--", color=GREY, lw=0.8, label=r"phase of a 10 kHz frequency offset")
ax.plot(xx, -2 * np.pi * 10e-3 * xx, "--", color=GREY, lw=0.8)
ax.axhline(0, color="k", lw=0.6)
ax.set_ylim(-1.8, 2.2)
ax.set_xlim(0, 23)
ax.set_xlabel(r"batch centre $\bar\tau$ ($\mu$s)")
ax.set_ylabel(r"phase offset $\Delta\phi$ (rad)")
ax.set_title("Ramsey fringe phase in each acquisition batch")
ax.legend(loc="upper left", frameon=False, fontsize=6.4)
save(fig, "fig8_ramsey_phase")

# ------------------------------------------------------------------ Fig. 9: timescales
n = 2048
depth = 500 * n**2 + n**2 * np.log2(n)          # Gidney & Ekera (2021), abstract-circuit measurement depth
t_prog = 96e-9                                  # programmed pi-pulse duration
TAU_R = (57e-6, 33e-6, 200e-6)                  # Rabi decay: best fit and 68% profile interval (Section 3)
rows = [(r"$\pi$ pulse (programmed)", t_prog, DATA_C, None),
        (r"Ramsey $T_2^*$", T2sG * 1e-6, DATA_C, None),
        (r"Echo $T_2$", T2 * 1e-6, DATA_C, None),
        (r"Rabi decay $\tau_R$", TAU_R[0], DATA_C, TAU_R[1:]),
        (r"Relaxation $T_1$", T1 * 1e-6, DATA_C, None),
        (r"Shor-2048 depth $\times$ 96 ns (illustrative)", depth * t_prog, FIT_C, None),
        (r"Shor-2048, surface-code estimate", 8 * 3600, FIT_C, None)]
Ncoh = T2 * 1e-6 / t_prog
print(f"Shor depth = {depth:.6e}; depth*96 ns = {depth*t_prog:.1f} s = {depth*t_prog/(T2*1e-6):.2e} T2;"
      f" N_coh = T2/96 ns = {Ncoh:.0f} +- {Ncoh*T2e/T2:.0f}; with T2*: {T2sG*1e-6/t_prog:.0f};"
      f" depth x (1-F) = {depth*1.21e-3:.2e}")
fig, ax = plt.subplots(figsize=(COL_W, 2.35))
y = np.arange(len(rows))[::-1]
ax.barh(y, [r[1] for r in rows], color=[r[2] for r in rows], height=0.62)
for yy, r in zip(y, rows):
    if r[3] is not None:
        ax.errorbar([r[1]], [yy], xerr=[[r[1] - r[3][0]], [r[3][1] - r[1]]], fmt="none", ecolor="k", capsize=2, lw=0.8)
ax.set_yticks(y)
ax.set_yticklabels([r[0] for r in rows], fontsize=7.0)
ax.set_xscale("log")
ax.set_xlim(1e-8, 1e6)
ax.set_xlabel("time (s)")
ax.set_title("Qubit timescales versus 2048-bit Shor factoring")
ax.tick_params(axis="y", which="both", right=False)
for yy, r in zip(y, rows):
    v = r[1] if r[3] is None else r[3][1]
    txt = (f"{r[1]*1e9:.0f} ns" if r[1] < 1e-6 else (f"{r[1]*1e6:.0f} µs" if r[1] < 1e-3 else
           (f"{r[1]:.0f} s" if r[1] < 1e4 else "8 h")))
    if r[3] is not None:
        txt = "57 µs (33–200)"
    ax.text(v * 1.6, yy, txt, va="center", fontsize=6.6)
save(fig, "fig9_timescales")
