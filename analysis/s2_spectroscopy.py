"""Section 2: readout-resonator and two-tone qubit spectroscopy (Figs. 2 and 3), 1 Dec 2026.

Acquisition (notebook section2_spectroscopy.ipynb): resonator readout IF swept -250..-200 MHz in 50 kHz
steps, 100 averages, 200 us wait; qubit drive IF swept 38.664..68.664 MHz in 100 kHz steps, 200 averages,
20 us 'saturation' pulse at half amplitude, readout at the fitted resonator IF, 200 us wait.

Fits
 * Resonator: (i) the notebook's Lorentzian dip on a linear background, fitted to |I+iQ| within
   +-1.5 MHz of the minimum (primary, used for all later readout); (ii) a complex notch model
   S21 = a e^{i alpha} e^{-2 pi i f tau} [1 - (Q_L/|Q_c|) e^{i phi} / (1 + 2 i Q_L (f - f_r)/f_r)]
   (Probst et al. 2015) fitted to I and Q in the same window, as a line-shape cross-check.
 * Qubit: exact replica of the notebook fit (primary, used to drive the qubit in Sections 3-4):
   common Lorentzian centre/width in I and Q, separate linear complex baselines, robust soft-L1
   loss, +-12 MHz window around the smoothed peak; plus a plain least-squares refit as a check.

Inputs : data/section2/resonator_raw_data.csv, data/section2/qubit_raw_data.csv
Outputs: figures/fig2_resonator.pdf, figures/fig3_qubit_spectroscopy.pdf, printed fit values
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit, least_squares
from scipy.signal import savgol_filter
from common import *

S2 = DATA / "section2"
CONFIG_RES_IF = -233.949527   # MHz, config_qolab.py
CONFIG_Q_IF = 72.16117631     # MHz, config_qolab.py

# ------------------------------------------------------------------ resonator, Lorentzian (primary)
r = pd.read_csv(S2 / "resonator_raw_data.csv")
f = r.Frequency_IF_MHz.values
z = r.I.values + 1j * r.Q.values
mag = np.abs(z)
f_guess = f[np.argmin(mag)]
win = np.abs(f - f_guess) <= 1.5


def notch(x, b, m, d, f0, g):          # g = half width at half maximum
    return b + m * (x - f0) - d * g**2 / ((x - f0) ** 2 + g**2)


p0 = [np.median(mag[win][:8]), 0, np.ptp(mag[win]), f_guess, 0.3]
pr, cr = curve_fit(notch, f[win], mag[win], p0=p0)
er = np.sqrt(np.diag(cr))
res_r = mag[win] - notch(f[win], *pr)
fr_if, fr_err = pr[3], er[3]
fwhm, fwhm_err = 2 * pr[4], 2 * er[4]
fr_mhz = LO_RO_GHZ * 1e3 + fr_if
QL = fr_mhz / fwhm
QL_err = QL * fwhm_err / fwhm
tau_ph = 1e3 / (2 * np.pi * fwhm)
print(f"Lorentzian: f_r = {fr_mhz/1e3:.7f} GHz (IF {fr_if:.4f} +- {fr_err:.4f} MHz), kappa/2pi = {fwhm:.3f} +- {fwhm_err:.3f} MHz,"
      f" Q_L = {QL:.0f} +- {QL_err:.0f}, 1/kappa = {tau_ph:.1f} +- {tau_ph*fwhm_err/fwhm:.1f} ns")
print(f"   minus config: {(fr_if-CONFIG_RES_IF)*1e3:.0f} kHz = {(fr_if-CONFIG_RES_IF)/fwhm:.2f} linewidths;"
      f" dip depth = {pr[2]/pr[0]:.2f} of baseline (minimum = {1-pr[2]/pr[0]:.2f} of baseline);"
      f" resid rms {res_r.std()*1e6:.1f} uV = {res_r.std()/pr[2]:.3f} of depth")

# ------------------------------------------------------------------ resonator, complex notch model (cross-check)
# The wide scan shows a linear phase slope (cable + processing delay ~0.40 us); it is a fit parameter here.
F0 = fr_mhz


def s21(p, x):
    """p = [a, alpha, tau(us), df0(MHz), Q_L/1e4, Q_L/|Q_c|, phi]; x = absolute frequency in MHz."""
    a, alpha, tau, df0, ql4, ratio, phi = p
    f0, ql = F0 + df0, ql4 * 1e4
    return a * np.exp(1j * alpha) * np.exp(-2j * np.pi * (x - F0) * tau) * \
        (1 - ratio * np.exp(1j * phi) / (1 + 2j * ql * (x - f0) / f0))


def notch_fit(half):
    w = np.abs(f - fr_if) <= half
    x, zw = LO_RO_GHZ * 1e3 + f[w], z[w]
    sc = np.abs(zw).mean()
    al = np.angle(np.exp(1j * np.angle(zw[0] * np.exp(2j * np.pi * (x[0] - F0) * 0.40)))
                  + np.exp(1j * np.angle(zw[-1] * np.exp(2j * np.pi * (x[-1] - F0) * 0.40))))
    res = lambda p: (lambda d: np.r_[d.real, d.imag])((s21(p, x) - zw) / sc)
    best = None
    for phi0 in (-0.6, -0.3, 0.0, 0.3, 0.6):
        sol = least_squares(res, [sc, al, 0.40, 0.0, QL / 1e4, pr[2] / pr[0], phi0],
                            bounds=([0, -np.inf, 0.2, -0.5, 0.1, 0, -np.pi], [np.inf, np.inf, 0.6, 0.5, 10, 1.5, np.pi]),
                            max_nfev=20000)
        if best is None or sol.cost < best.cost:
            best = sol
    J = best.jac
    cov = np.linalg.pinv(J.T @ J) * np.sum(best.fun**2) / (len(best.fun) - len(best.x))
    return best, np.sqrt(np.diag(cov)), w, x, zw


notch_results = {}
for half in (1.5, 3.0):
    sol, ec, w, x, zw = notch_fit(half)
    f0c, qlc = F0 + sol.x[3], sol.x[4] * 1e4
    kap = f0c / qlc
    kap_e = kap * ec[4] / sol.x[4]
    Qc_abs = qlc / sol.x[5]
    Qi = 1 / (1 / qlc - np.cos(sol.x[6]) / Qc_abs)
    notch_results[half] = (sol, w)
    print(f"Complex notch (+-{half} MHz): IF {f0c - LO_RO_GHZ*1e3:.4f} +- {ec[3]:.4f} MHz, Q_L = {qlc:.0f} +- {ec[4]*1e4:.0f},"
          f" kappa/2pi = {kap:.3f} +- {kap_e:.3f} MHz, |Q_c| = {Qc_abs:.0f}, Q_i = {Qi:.0f}, phi = {sol.x[6]:.2f} rad,"
          f" delay {sol.x[2]*1e3:.0f} ns; complex resid rms {np.abs(s21(sol.x, x) - zw).std()*1e6:.1f} uV;"
          f" centre - Lorentzian = {(f0c - fr_mhz)*1e3:+.0f} kHz, kappa - Lorentzian = {(kap - fwhm)*1e3:+.0f} kHz")
sol = notch_results[1.5][0]
res_c = mag[win] - np.abs(s21(sol.x, LO_RO_GHZ * 1e3 + f[win]))

fig = plt.figure(figsize=(COL_W, 3.9))
gs = fig.add_gridspec(2, 1, height_ratios=(1, 1.55), hspace=0.42)
ax0 = fig.add_subplot(gs[0])
ax0.plot(f, mag * 1e3, ".", color=DATA_C, ms=1.2)
ax0.axvspan(f[win].min(), f[win].max(), color=ALT_C, alpha=0.25, lw=0, label="fit window")
ax0.axvline(CONFIG_RES_IF, color=GREY, ls=":", lw=0.9, label="config value")
ax0.set_xlabel("Readout IF (MHz)")
ax0.set_ylabel(r"$|I+iQ|$ (mV)")
ax0.set_title("(a) Feedline scan, 50 MHz window")
ax0.legend(loc="lower right", frameon=False)
ax, axr = data_fit_resid(fig, gs[1])
ff = np.linspace(f[win].min(), f[win].max(), 600)
ax.plot(f[win], mag[win] * 1e3, "o", color=DATA_C, ms=2.4, mfc="none", mew=0.7, label="data")
ax.plot(ff, notch(ff, *pr) * 1e3, "-", color=FIT_C, label="Lorentzian (primary)")
zz = s21(sol.x, LO_RO_GHZ * 1e3 + ff)
ax.plot(ff, np.abs(zz) * 1e3, "--", color=ALT_C, lw=1.0, label="complex notch")
ax.axvline(fr_if, color=FIT_C, ls=":", lw=0.7)
ax.set_ylabel(r"$|I+iQ|$ (mV)")
ax.set_title(f"(b) Resonance: IF {fr_if:.3f} MHz, FWHM {fwhm:.2f} MHz")
ax.legend(loc="lower right", frameon=False, fontsize=6.4)
axr.plot(f[win], res_r * 1e6, ".", color=FIT_C, ms=2.6, label="Lorentzian")
axr.plot(f[win], res_c * 1e6, "x", color=ALT_C, ms=2.4, mew=0.6, label="notch")
axr.set_ylabel(r"resid. ($\mu$V)")
axr.set_xlabel("Readout IF (MHz)")
axr.xaxis.set_major_locator(plt.MultipleLocator(1.0))
save(fig, "fig2_resonator")

# ------------------------------------------------------------------ qubit: replica of the notebook fit (primary)
q = pd.read_csv(S2 / "qubit_raw_data.csv")
fq = q.Frequency_IF_MHz.values
Z = q.I.values + 1j * q.Q.values
Zs = savgol_filter(q.I.values, 21, 2) + 1j * savgol_filter(q.Q.values, 21, 2)
ne = max(5, len(Z) // 10)
ref = np.mean(np.r_[Zs[:ne], Zs[-ne:]])
fg = fq[int(np.argmax(np.abs(Zs - ref)))]
m = np.abs(fq - fg) <= 12.0
fd, Zd = fq[m], Z[m]
fref = fd.mean()
sc = max(np.max(np.abs(Zd - ref)), 1e-8)


def qmodel(x, p):
    f0, g, b0r, b0i, b1r, b1i, ar, ai = p
    L = g**2 / ((x - f0) ** 2 + g**2)
    return sc * ((b0r + 1j * b0i) + (b1r + 1j * b1i) * (x - fref) + (ar + 1j * ai) * L)


def qres(p):
    d = (qmodel(fd, p) - Zd) / sc
    return np.r_[d.real, d.imag]


k = max(5, len(fd) // 8)
zl, zr = Zd[:k].mean() / sc, Zd[-k:].mean() / sc
fl, frr = fd[:k].mean(), fd[-k:].mean()
sl = (zr - zl) / (frr - fl)
bg = (zl + zr) / 2 - sl * ((fl + frr) / 2 - fref)
a0 = Zd[int(np.argmin(np.abs(fd - fg)))] / sc - (bg + sl * (fg - fref))
fits = {}
for loss in ("soft_l1", "linear"):
    bestq = None
    for g0 in (1.0, 2.5, 5.0, 8.0):
        t = least_squares(qres, [fg, g0, bg.real, bg.imag, sl.real, sl.imag, a0.real, a0.imag],
                          bounds=([fd.min(), 0.1] + [-np.inf] * 6, [fd.max(), 30] + [np.inf] * 6),
                          loss=loss, f_scale=0.08, max_nfev=10000, x_scale="jac")
        if bestq is None or t.cost < bestq.cost:
            bestq = t
    covq = np.linalg.pinv(bestq.jac.T @ bestq.jac) * np.sum(bestq.fun**2) / (len(bestq.fun) - len(bestq.x))
    fits[loss] = (bestq, np.sqrt(np.diag(covq)))
qs, eqs = fits["soft_l1"]
fq_if, fq_err, fwq, fwq_err = qs.x[0], eqs[0], 2 * qs.x[1], 2 * eqs[1]
ql_, eql_ = fits["linear"]
print(f"qubit (notebook fit, soft-L1): IF {fq_if:.4f} +- {fq_err:.4f} MHz -> {LO_XY_GHZ + fq_if/1e3:.6f} GHz;"
      f" FWHM = {fwq:.3f} +- {fwq_err:.3f} MHz; minus config {1e3*(fq_if-CONFIG_Q_IF):.0f} kHz")
print(f"qubit (plain least squares, same window): IF {ql_.x[0]:.4f} +- {eql_[0]:.4f} MHz, FWHM {2*ql_.x[1]:.3f} +- {2*eql_[1]:.3f} MHz")
A = qs.x[6] + 1j * qs.x[7]
u = A / abs(A)
base = sc * ((qs.x[2] + 1j * qs.x[3]) + (qs.x[4] + 1j * qs.x[5]) * (fq - fref))
sig = np.real((Z - base) * np.conj(u))
curve = lambda x: sc * abs(A) * qs.x[1] ** 2 / ((x - fq_if) ** 2 + qs.x[1] ** 2)
res_q = sig[m] - curve(fd)
print(f"   peak / residual rms = {sc*abs(A)/np.std(res_q):.1f}; Delta = f_q - f_r = {(LO_XY_GHZ*1e3 + fq_if - fr_mhz):.1f} MHz;"
      f" config offset / FWHM = {(CONFIG_Q_IF-fq_if)/fwq:.2f}")
# residual scatter vs signal level
inner = np.abs(fd - fq_if) < fwq / 2
print(f"   residual rms inside FWHM {np.std(res_q[inner])*1e6:.1f} uV, outside {np.std(res_q[~inner])*1e6:.1f} uV")

fig = plt.figure(figsize=(COL_W, 2.7))
ax, axr = data_fit_resid(fig, fig.add_gridspec(1, 1)[0])
xx = np.linspace(fq.min(), fq.max(), 800)
ax.plot(fq, sig * 1e6, ".", color=DATA_C, ms=2.0, label="data (projected)")
ax.plot(xx, curve(xx) * 1e6, "-", color=FIT_C, label="Lorentzian fit (I and Q)")
ax.axvline(fq_if, color=FIT_C, ls="--", lw=0.7)
ax.annotate(f"configured IF {CONFIG_Q_IF:.2f} MHz\n(off scale, +{CONFIG_Q_IF-fq_if:.1f} MHz)", xy=(0.99, 0.75),
            xycoords="axes fraction", ha="right", fontsize=6.5, color=GREY)
ax.set_ylabel(r"signal ($\mu$V)")
ax.set_title(f"Two-tone spectroscopy: IF {fq_if:.3f} MHz, FWHM {fwq:.2f} MHz")
ax.legend(loc="upper left", frameon=False)
axr.plot(fd, res_q * 1e6, ".", color=DATA_C, ms=2.0)
axr.set_ylabel(r"resid. ($\mu$V)")
axr.set_xlabel("Qubit drive IF (MHz)")
save(fig, "fig3_qubit_spectroscopy")

# ------------------------------------------------------------------ uncertainty of the robust fit: pairs bootstrap
rng = np.random.default_rng(3)
bt = []
for _ in range(300):
    ii = np.sort(rng.integers(0, len(fd), len(fd)))
    fb, Zb = fd[ii], Zd[ii]
    def rb(p):
        d = (qmodel(fb, p) - Zb) / sc
        return np.r_[d.real, d.imag]
    t = least_squares(rb, qs.x, bounds=([fd.min(), 0.1] + [-np.inf] * 6, [fd.max(), 30] + [np.inf] * 6),
                      loss="soft_l1", f_scale=0.08, max_nfev=10000, x_scale="jac")
    bt.append(t.x[:2])
bt = np.array(bt)
print(f"qubit robust fit, pairs bootstrap (300 resamples of frequency points): centre +-{bt[:,0].std()*1e3:.0f} kHz,"
      f" FWHM +-{2*bt[:,1].std():.2f} MHz (Jacobian estimates: +-{fq_err*1e3:.0f} kHz, +-{fwq_err:.2f} MHz)")

# ------------------------------------------------------------------ finite-duration (20 us) Bloch model of the spectroscopy line
from scipy.linalg import expm
# Model: constant-drive Markovian Bloch equations in the drive frame, initial ground state, T1 = 59.87 us,
# Omega/2pi = f_R/2 = 2.634 MHz (half amplitude, Rabi rate assumed linear in amplitude), pulse length 20 us,
# relaxation toward the ground state; T2 is an assumed effective (exponential) transverse time.
T1_, f_half = 59.87, 5.2679 / 2           # us, MHz
def p1_after(det_mhz, T2_, t_us=20.0):
    W, D = 2 * np.pi * f_half, 2 * np.pi * det_mhz
    M = np.array([[-1 / T2_, -D, 0, 0],
                  [D, -1 / T2_, -W, 0],
                  [0, W, -1 / T1_, -1 / T1_],     # relaxation toward w = -1 (ground)
                  [0, 0, 0, 0]])
    x = expm(M * t_us) @ np.array([0, 0, -1, 1.0])
    return (1 + x[2]) / 2
def fwhm_of(fun):
    """Linewidth rule: outermost crossings of half the global peak population on a 2 kHz detuning grid.
    The finite-pulse line carries fringes, so the width depends on this definition."""
    dd = np.arange(-15, 15 + 1e-9, 0.002)
    y = np.array([fun(d) for d in dd])
    half = y.max() / 2
    above = dd[y >= half]
    return above.max() - above.min(), y.max()
for lab, T2_ in [("2T1", 2 * T1_), ("echo T2", 19.57), ("Gaussian T2*", 11.38), ("exp. T2*", 9.51)]:
    ss = (1 / (np.pi * T2_)) * np.sqrt(1 + (2 * np.pi * f_half) ** 2 * T1_ * T2_)
    w20, pk = fwhm_of(lambda d: p1_after(d, T2_))
    print(f"   T2 = {lab:13s}: steady-state FWHM {ss:.2f} MHz; after a 20 us pulse FWHM {w20:.2f} MHz (peak P1 {pk:.2f})")
