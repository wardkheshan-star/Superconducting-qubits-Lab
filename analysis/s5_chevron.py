"""Section 5 (elective): Rabi chevron around the spectroscopic qubit frequency (Fig. 10). 1 Dec 2026.

Inputs : data/section5/chevron_grid.csv (population per drive IF and duration, per-row
         reference scale), data/section5/trace_fits.csv (per-row damped-cosine fits),
         data/section5/pilot_53.566_MHz.npz (pilot scan with idle/pi references)
Outputs: figures/fig10_chevron.pdf, printed fit values
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from common import *

S5 = DATA / "section5"
F_SEC2 = 53.565521   # MHz IF, Section 2 spectroscopy (1 Dec 2026)
F_RAMSEY = (53.2810, 53.8501)   # Section 4 Ramsey candidates, |Delta| = 284.5 kHz

# pilots: does an idle-vs-pi reference produce any contrast at the old and new frequency?
for name in ["pilot_53.566_MHz.npz"]:
    d = np.load(S5 / name)
    gap = np.abs(d["excited"] - d["ground"])
    noise = np.abs(d["ground"] - d["ground"].mean()).mean()
    print(f"{name}: |pi - idle| = {gap.mean()*1e6:.1f} uV, scatter of idle ref = {noise*1e6:.1f} uV,"
          f" ratio {gap.mean()/noise:.1f}")

g = pd.read_csv(S5 / "chevron_grid.csv")
tf = pd.read_csv(S5 / "trace_fits.csv")
fd = tf.drive_if_MHz.values
fr, frs = tf.f_MHz.values, tf.f_SE_MHz.values
con, cons = tf.contrast.values, tf.contrast_SE.values

gen = lambda x, f0, x0: np.sqrt(f0**2 + (x - x0) ** 2)
p, c = curve_fit(gen, fd, fr, p0=[5.2, 53.3], sigma=frs, absolute_sigma=True)
e = np.sqrt(np.diag(c))
res = (fr - gen(fd, *p)) / frs
chi2 = np.sum(res**2) / (len(fd) - 2)
lor = lambda x, A, x0, f0: A * f0**2 / (f0**2 + (x - x0) ** 2)
q, cq = curve_fit(lor, fd, con, p0=[1, 53.3, 5.2], sigma=cons, absolute_sigma=True)
eq = np.sqrt(np.diag(cq))
chi2c = np.sum(((con - lor(fd, *q)) / cons) ** 2) / (len(fd) - 3)
f0, x0 = p
print(f"generalized-Rabi fit: f0 = {f0:.4f} +- {e[0]:.4f} MHz, f_q = {x0:.4f} +- {e[1]:.4f} MHz IF"
      f" ({LO_XY_GHZ + x0/1e3:.6f} GHz), chi2_nu = {chi2:.2f};"
      f" errors x sqrt(chi2_nu): +-{e[0]*np.sqrt(chi2):.4f}, +-{e[1]*np.sqrt(chi2):.4f}")
print(f"   t_pi = {1e3/(2*f0):.2f} +- {1e3*e[0]/(2*f0**2):.2f} ns; shift from Section 2: {x0 - F_SEC2:.3f} MHz;"
      f" Section 3 f_R (5.2679 MHz at {F_SEC2:.3f}) vs sqrt(f0^2+delta^2) = {np.hypot(f0, F_SEC2-x0):.4f} MHz")
print(f"   chevron centre minus spectroscopy: {1e3*(x0-F_SEC2):.0f} kHz = {(x0-F_SEC2)/0.07346:.1f} sigma;"
      f" minus Ramsey candidates: {1e3*(x0-F_RAMSEY[0]):.0f} / {1e3*(x0-F_RAMSEY[1]):.0f} kHz")
print(f"contrast Lorentzian: A = {q[0]:.3f} +- {eq[0]:.3f}, centre {q[1]:.3f} +- {eq[1]:.3f},"
      f" f0 = {q[2]:.3f} +- {eq[2]:.3f} MHz, chi2_nu = {chi2c:.2f}")

# ---------------------------------------------------------------- extended model: Rabi rate varying with drive frequency
XREF = 53.4
gen2 = lambda x, a, x0, b: np.sqrt((a + b * (x - XREF)) ** 2 + (x - x0) ** 2)
best2 = None
for b0 in (-0.02, -0.005, 0.005, 0.02):
    try:
        pp_, cc_ = curve_fit(gen2, fd, fr, p0=[f0, x0, b0], sigma=frs, absolute_sigma=True, maxfev=20000)
    except RuntimeError:
        continue
    c2v = np.sum(((fr - gen2(fd, *pp_)) / frs) ** 2)
    if best2 is None or c2v < best2[0]:
        best2 = (c2v, pp_, cc_)
_, p2, c2 = best2
e2 = np.sqrt(np.diag(c2))
chi2b = np.sum(((fr - gen2(fd, *p2)) / frs) ** 2) / (len(fd) - 3)
print(f"extended model f0(fd) = a + b (fd - fq): a = {p2[0]:.4f} +- {e2[0]:.4f}, b = {p2[2]*1e3:.2f} +- {e2[2]*1e3:.2f} kHz/MHz,"
      f" fq = {p2[1]:.4f} +- {e2[1]:.4f} MHz, chi2_nu = {chi2b:.2f} (constant model {chi2:.2f})")
from scipy.stats import chi2 as chi2dist
print(f"   constant model: chi2 = {chi2*(len(fd)-2):.1f}, nu = {len(fd)-2}, p = {chi2dist.sf(chi2*(len(fd)-2), len(fd)-2):.2e};"
      f" contrast model p = {chi2dist.sf(chi2c*(len(fd)-3), len(fd)-3):.3f}")

m_lo = fd < 62
pl, cl = curve_fit(gen, fd[m_lo], fr[m_lo], p0=[f0, x0], sigma=frs[m_lo], absolute_sigma=True)
el = np.sqrt(np.diag(cl))
c2l = np.sum(((fr[m_lo] - gen(fd[m_lo], *pl)) / frs[m_lo]) ** 2)
print(f"without the 3 highest-frequency rows: f0 = {pl[0]:.4f} +- {el[0]:.4f}, centre = {pl[1]:.4f} +- {el[1]:.4f} MHz,"
      f" chi2_nu = {c2l/(m_lo.sum()-2):.2f}, p = {chi2dist.sf(c2l, m_lo.sum()-2):.3f}")
print(f"note: a linear drive-strength slope f0 -> f0 (1 + eta (fd - fq)) is degenerate with the centre and shifts it by -f0^2 eta;"
      f" eta = 1%/MHz -> {-f0**2*0.01*1e3:.0f} kHz")

# bias of the two centre estimators under a small linear drive-strength slope (simulated on the measured grid)
def centre_shifts(eta):
    xx_ = fd - x0
    a_ = f0 * (1 + eta * xx_)
    fr_s = np.sqrt(a_**2 + xx_**2)
    c_s = a_**2 / fr_s**2
    pf, _ = curve_fit(lambda x, a, c: np.hypot(a, x - c), xx_, fr_s, p0=[f0, 0])
    pc_, _ = curve_fit(lambda x, A, c, a: A * a**2 / (a**2 + (x - c) ** 2), xx_, c_s, p0=[1, 0, f0])
    return pf[1], pc_[1]
sf_, sc_ = centre_shifts(1e-3)
ratio_c = sc_ / sf_
S = (q[1] - x0) / (ratio_c - 1)        # shift of the frequency-fit centre caused by the slope
S_e = eq[1] / abs(ratio_c - 1)
x_true = x0 - S
print(f"slope bias (eta = 0.1%/MHz): frequency centre {sf_*1e3:+.1f} kHz, contrast centre {sc_*1e3:+.1f} kHz (ratio {ratio_c:.2f})")
print(f"   observed contrast - frequency centre = {(q[1]-x0)*1e3:+.0f} +- {eq[1]*1e3:.0f} kHz -> implied eta = {-S/(f0**2)*100:.2f} %/MHz;"
      f" bias-corrected centre = {x_true:.4f} +- {S_e:.4f} MHz")

# ---------------------------------------------------------------- block bootstrap of the whole pipeline
import json
st = json.loads((S5 / "settings.json").read_text())
batches = [np.load(S5 / f"batch_0{k}.npz") for k in range(1, 8)]
times_all = np.array(st["times_ns"], float)
sem_grid = pd.read_csv(S5 / "chevron_grid.csv").SEM.values.reshape(31, len(times_all))


def population(sel):
    pop = np.zeros((31, len(times_all)))
    for bi, b in enumerate(batches):
        iq, g, e = b["iq"], b["ground"], b["excited"]
        idx = sel[bi]
        axis = (e[idx] - g[idx]).mean(0)
        zm = iq[idx].mean(0)
        for k, row in enumerate(b["indices"]):
            pop[row] = np.real((zm[k] - g[idx].mean(0)) * np.conj(axis)) / abs(axis) ** 2
    return pop


def trace(t, base, c, s_, f, d):
    ang = 2 * np.pi * f * t / 1000
    return base + np.exp(-d * t / 1000) * (c * np.cos(ang) + s_ * np.sin(ang))


row_p0 = []
for j in range(31):     # seeds from the original per-row fits
    row_p0.append([0.5, 0.25, 0.0, fr[j], 0.05])


def pipeline(pop):
    fs, cs = [], []
    for j in range(31):
        try:
            q_, _ = curve_fit(trace, times_all, pop[j], p0=row_p0[j], sigma=sem_grid[j], maxfev=5000,
                              bounds=([-np.inf] * 3 + [fr[j] * 0.8, 0], [np.inf] * 3 + [fr[j] * 1.2, 10]))
        except RuntimeError:
            return None
        fs.append(q_[3]); cs.append(2 * np.hypot(q_[1], q_[2]))
    fs, cs = np.array(fs), np.array(cs)
    pp, _ = curve_fit(gen, fd, fs, p0=[f0, x0], sigma=frs)
    pc, _ = curve_fit(lor, fd, cs, p0=q, sigma=cons)
    return pp[0], pp[1], pc[0], pc[1]


rng = np.random.default_rng(7)
base_fit = pipeline(population([np.arange(12)] * 7))
boot = []
n_fail = 0
for _ in range(300):
    # resample the 12 blocks with replacement independently within each of the 7 acquisition batches;
    # the idle/pi references of the resampled blocks are re-averaged, so the normalization is recomputed
    out = pipeline(population([rng.integers(0, 12, 12) for _ in range(7)]))
    if out is not None:
        boot.append(out)
    else:
        n_fail += 1
boot = np.array(boot)
bs = boot.std(axis=0)
print(f"block bootstrap ({len(boot)} replicates, blocks resampled with their references):"
      f" f0 = {base_fit[0]:.4f} +- {bs[0]:.4f} MHz, centre = {base_fit[1]:.4f} +- {bs[1]:.4f} MHz;"
      f" contrast A = {base_fit[2]:.3f} +- {bs[2]:.3f}, contrast centre = {base_fit[3]:.3f} +- {bs[3]:.3f} MHz;"
      f" corr(f-centre, contrast-centre) = {np.corrcoef(boot[:,1], boot[:,3])[0,1]:+.2f}")
print(f"   failed replicates excluded: {n_fail}")
cov_c = np.cov(boot[:, 1], boot[:, 3])
diff_e = np.sqrt(cov_c[0, 0] + cov_c[1, 1] - 2 * cov_c[0, 1])
w_f, w_c = -ratio_c / (1 - ratio_c), 1 / (1 - ratio_c)       # (0.79 c_f + c_A)/1.79
corr_c = w_f * base_fit[1] + w_c * base_fit[3]
corr_e = np.sqrt(w_f**2 * cov_c[0, 0] + w_c**2 * cov_c[1, 1] + 2 * w_f * w_c * cov_c[0, 1])
eta = (base_fit[3] - base_fit[1]) / ((1 - ratio_c) * base_fit[0] ** 2)
eta_e = diff_e / ((1 - ratio_c) * base_fit[0] ** 2)
print(f"   paired bootstrap: cov(c_f, c_A) corr = {cov_c[0,1]/np.sqrt(cov_c[0,0]*cov_c[1,1]):+.2f};"
      f" c_A - c_f = {(base_fit[3]-base_fit[1])*1e3:+.0f} +- {diff_e*1e3:.0f} kHz;"
      f" eta = {eta*100:.3f} +- {eta_e*100:.3f} %/MHz ({eta/eta_e:.2f} sigma);"
      f" model-conditional centre ({-ratio_c:.2f} c_f + c_A)/{1-ratio_c:.2f} = {corr_c:.4f} +- {corr_e:.4f} MHz")
print(f"   rescaled f0 error {e[0]*np.sqrt(chi2)*1e3:.1f} kHz -> rescaled t_pi error {500*e[0]*np.sqrt(chi2)/f0**2:.3f} ns")
print(f"   t_pi from bootstrap: {500/base_fit[0]:.2f} +- {500*bs[0]/base_fit[0]**2:.2f} ns")

# heat map
fdrive = np.sort(g.drive_if_MHz.unique())
times = np.sort(g.time_ns.unique())
Z = g.pivot(index="drive_if_MHz", columns="time_ns", values="population_reference_scale").loc[fdrive, times].values
print(f"grid {Z.shape}, shots/point 192, step {np.diff(fdrive).mean()*1e3:.1f} kHz x {np.diff(times).mean():.0f} ns")

fig = plt.figure(figsize=(PAGE_W, 3.0))
gs = fig.add_gridspec(1, 3, width_ratios=(1.35, 1, 1), wspace=0.48)
ax = fig.add_subplot(gs[0])
df = np.diff(fdrive).mean()
im = ax.imshow(Z, origin="lower", aspect="auto", cmap="viridis", vmin=0, vmax=1,
               extent=[times[0] - 4, times[-1] + 4, fdrive[0] - df / 2, fdrive[-1] + df / 2])
ax.axhline(x0, color="w", ls="--", lw=0.8)
ax.set_xlabel("drive duration (ns)")
ax.set_ylabel("drive IF (MHz)")
ax.set_title("(a) Rabi chevron")
cb = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.06)
cb.ax.set_title(r"norm. $P_1$", fontsize=7)
ax.axhline(F_SEC2, color="w", ls=":", lw=0.9)

axb, axbr = data_fit_resid(fig, gs[1])
xx = np.linspace(fd.min() - 0.3, fd.max() + 0.3, 600)
axb.errorbar(fd, fr, frs, fmt="o", color=DATA_C, ms=2.6, elinewidth=0.6, capsize=0, label="per-row fit")
axb.plot(xx, gen(xx, *p), "-", color=FIT_C, label=r"$\sqrt{f_0^2+\delta^2}$ fit")
axb.axvline(x0, color=GREY, ls="--", lw=0.8)
axb.axvline(F_SEC2, color=GREY, ls=":", lw=0.9)
axb.set_ylabel("oscillation frequency (MHz)")
axb.set_title(rf"(b) $f_0$ = {f0:.3f} MHz, $f_q$ = {x0:.2f} MHz")
axb.legend(loc="upper center", frameon=False)
axbr.errorbar(fd, res, 1, fmt=".", color=DATA_C, ms=3, elinewidth=0.5)
axbr.set_ylabel(r"resid. ($\sigma$)")
axbr.set_xlabel("drive IF (MHz)")

axc, axcr = data_fit_resid(fig, gs[2])
axc.errorbar(fd, con, cons, fmt="o", color=DATA_C, ms=2.6, elinewidth=0.6, capsize=0, label="per-row fit")
axc.plot(xx, lor(xx, *q), "-", color=FIT_C, label=r"$A f_0^2/(f_0^2+\delta^2)$")
axc.axvline(x0, color=GREY, ls="--", lw=0.8)
axc.axvline(F_SEC2, color=GREY, ls=":", lw=0.9)
axc.set_ylabel("oscillation contrast")
axc.set_title(rf"(c) contrast, $\chi^2_\nu$ = {chi2c:.2f}")
axc.legend(loc="upper left", frameon=False, fontsize=6.4)
axc.set_ylim(0, 1.25)
axcr.errorbar(fd, (con - lor(fd, *q)) / cons, 1, fmt=".", color=DATA_C, ms=3, elinewidth=0.5)
axcr.set_ylabel(r"resid. ($\sigma$)")
axcr.set_xlabel("drive IF (MHz)")
save(fig, "fig10_chevron")
