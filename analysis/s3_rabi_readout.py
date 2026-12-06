"""Section 3: time Rabi (Fig. 4), single-shot discrimination (Fig. 5), repeated pi pulses (Fig. 6). 1 Dec 2026.

Inputs : data/section3/part1_rabi_raw.npz   (averaged I, Q versus drive duration)
         data/section3/part2_shots_raw.npz  (5000 single shots per prepared state)
         data/section3/part3_pi_train_raw.npz (assigned P1 versus number of pi pulses)
Outputs: figures/fig4_rabi.pdf, fig5_readout.pdf, fig6_pitrain.pdf, printed fit values
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit, minimize
from scipy.special import erfc
from scipy.stats import norm
from common import *

S3 = DATA / "section3"
F_Q_GHZ = LO_XY_GHZ + 53.565521e-3

# ------------------------------------------------------------------ single shots (needed for the Rabi population scale)
sh = np.load(S3 / "part2_shots_raw.npz")
zg = sh["I_g"] + 1j * sh["Q_g"]
ze = sh["I_e"] + 1j * sh["Q_e"]
mu0, mu1 = zg.mean(), ze.mean()
u = (mu1 - mu0) / abs(mu1 - mu0)


def proj(z):
    return np.real((z - mu0) * np.conj(u))      # volts along the discrimination axis, 0 at the |0> centroid


xg, xe = proj(zg), proj(ze)
thr = (proj(0.0004300063880666617 * np.exp(1j * 0) * 0 + mu0)  # placeholder, replaced below
       if False else None)
# threshold that maximizes the assignment fidelity
grid = np.linspace(min(xg.min(), xe.min()), max(xg.max(), xe.max()), 4000)
Fs = [0.5 * ((xg < t).mean() + (xe >= t).mean()) for t in grid]
thr = grid[int(np.argmax(Fs))]
P00, P11 = (xg < thr).mean(), (xe >= thr).mean()
F_RO = 0.5 * (P00 + P11)
print(f"readout: P(0|0) = {P00:.4f}, P(1|1) = {P11:.4f}, F_RO = {F_RO:.4f}  (notebook 0.9166 / 0.9406 / 0.9286)")
print(f"   centroid separation {abs(mu1-mu0)*1e6:.1f} uV, axis angle {np.degrees(np.angle(u)):.1f} deg")

sF = 0.5 * np.sqrt(P00 * (1 - P00) / len(xg) + P11 * (1 - P11) / len(xe))
print(f"   binomial uncertainty of F_RO: +-{sF:.4f}")
# cross-validation: build axis and threshold on one half of the shots, evaluate on the other half
rng = np.random.default_rng(1)
Fcv = []
for rep in range(50):
    ig, ie = rng.permutation(len(zg)), rng.permutation(len(ze))
    for tr_g, te_g, tr_e, te_e in [(ig[:2500], ig[2500:], ie[:2500], ie[2500:]), (ig[2500:], ig[:2500], ie[2500:], ie[:2500])]:
        m0_, m1_ = zg[tr_g].mean(), ze[tr_e].mean()
        uu = (m1_ - m0_) / abs(m1_ - m0_)
        a_ = np.real((zg[tr_g] - m0_) * np.conj(uu)); b_ = np.real((ze[tr_e] - m0_) * np.conj(uu))
        gr = np.linspace(min(a_.min(), b_.min()), max(a_.max(), b_.max()), 1500)
        th = gr[int(np.argmax([0.5 * ((a_ < q).mean() + (b_ >= q).mean()) for q in gr]))]
        Fcv.append(0.5 * ((np.real((zg[te_g] - m0_) * np.conj(uu)) < th).mean() + (np.real((ze[te_e] - m0_) * np.conj(uu)) >= th).mean()))
Fcv = np.array(Fcv)
print(f"   held-out F_RO (50 random 50/50 splits, both directions): {Fcv.mean():.4f} +- {Fcv.std():.4f} (spread)")

# two-component Gaussian mixture, shared centres/widths, fitted by maximum likelihood
def nll(p):
    m0, s0, m1, s1, e0, e1 = p
    if s0 <= 0 or s1 <= 0 or not (0 <= e0 < 0.5) or not (0 <= e1 < 0.5):
        return 1e18
    L0 = (1 - e0) * norm.pdf(xg, m0, s0) + e0 * norm.pdf(xg, m1, s1)
    L1 = (1 - e1) * norm.pdf(xe, m1, s1) + e1 * norm.pdf(xe, m0, s0)
    return -(np.log(L0 + 1e-300).sum() + np.log(L1 + 1e-300).sum())


D = abs(mu1 - mu0)
res = minimize(nll, [0, 0.2 * D, D, 0.2 * D, 0.05, 0.05], method="Nelder-Mead",
               options=dict(maxiter=40000, xatol=1e-10, fatol=1e-6))
m0, s0, m1, s1, e0, e1 = res.x
# uncertainties from the numerical Hessian
from numpy.linalg import inv
h = np.array([abs(v) * 1e-3 + 1e-9 for v in res.x])
H = np.zeros((6, 6))
for i in range(6):
    for j in range(6):
        def f(di, dj):
            q = res.x.copy(); q[i] += di; q[j] += dj; return nll(q)
        H[i, j] = (f(h[i], h[j]) - f(h[i], -h[j]) - f(-h[i], h[j]) + f(-h[i], -h[j])) / (4 * h[i] * h[j])
errs = np.sqrt(np.abs(np.diag(inv(H))))
sig = 0.5 * (s0 + s1)
snr = (m1 - m0) / sig
eps_ov = 0.5 * erfc((m1 - m0) / (2 * np.sqrt(2) * sig))
print(f"   mixture component centres {m0*1e6:.1f}, {m1*1e6:.1f} uV -> component separation {(m1-m0)*1e6:.1f} uV"
      f" (prepared-state centroid separation {D*1e6:.1f} uV = component separation x (1 - e0 - e1) = {(m1-m0)*(1-e0-e1)*1e6:.1f})")
print(f"   mixture: widths {s0*1e6:.1f}, {s1*1e6:.1f} uV; separation {snr:.2f} sigma; overlap error {100*eps_ov:.3f}%/state")
print(f"   excited fraction in |0> prep e0 = {e0:.4f} +- {errs[4]:.4f}; ground fraction in |1> prep e1 = {e1:.4f} +- {errs[5]:.4f}")
T_eff = F_Q_GHZ * H_OVER_KB_K_PER_GHZ / np.log((1 - e0) / e0)
T_bound = F_Q_GHZ * H_OVER_KB_K_PER_GHZ / np.log(P00 / (1 - P00))
print(f"   T_eff from mixture e0 = {1e3*T_eff:.0f} mK; bound from P(1|0) = {1e3*T_bound:.0f} mK")
print(f"   1.5 us readout decay estimate 1-exp(-1.5/59.9) = {100*(1-np.exp(-1.5/59.87)):.1f}%")

# ------------------------------------------------------------------ Rabi
rb = np.load(S3 / "part1_rabi_raw.npz")
t = rb["duration_ns"]
P = proj(rb["I"] + 1j * rb["Q"]) / D             # population on the single-shot centroid scale


def rabi(t, a, b, f, tau, C):
    return np.exp(-t / tau) * (a * np.cos(2 * np.pi * f * t) + b * np.sin(2 * np.pi * f * t)) + C


p, c = curve_fit(rabi, t, P, p0=[-0.45, 0, 0.00527, 30000, 0.5], maxfev=20000)
e = np.sqrt(np.diag(c))
r = P - rabi(t, *p)
fR, fR_e = p[2] * 1e3, e[2] * 1e3
amp = np.hypot(p[0], p[1])
print(f"Rabi: f_R = {fR:.4f} +- {fR_e:.4f} MHz, tau_R = {p[3]/1e3:.0f} +- {e[3]/1e3:.0f} us, t_pi = {1e3/(2*fR):.3f} +- {1e3*fR_e/(2*fR**2):.3f} ns,"
      f" amp = {amp:.3f}, offset {p[4]:.3f}, resid rms {r.std():.4f}  (notebook 5.2679 MHz, 94.91 ns, 57 +- 42 us)")
print(f"   pi pulse played: 24 cycles = 96 ns x amplitude {94.91/96:.4f}")
# profile likelihood for the decay rate Gamma_R = 1/tau_R (noise level from the residual rms, chi2_nu = 1)
s_pt = np.sqrt(np.sum(r**2) / (len(t) - 5))
def chi2_at(G):
    g = lambda t, a, b, f, C: rabi(t, a, b, f, 1 / G if G > 0 else 1e12, C)
    q0 = [p[0], p[1], p[2], p[4]]
    qq, _ = curve_fit(g, t, P, p0=q0, maxfev=20000)
    return np.sum(((P - g(t, *qq)) / s_pt) ** 2)
Gs = np.linspace(0, 0.12, 241)          # 1/us
c2 = np.array([chi2_at(G * 1e-3) for G in Gs])
c2 -= c2.min()
Gbest = Gs[np.argmin(c2)]
in68 = Gs[c2 <= 1.0]
in95 = Gs[c2 <= 3.84]
print(f"   Gamma_R profile: best {Gbest:.4f} /us; 68% interval [{in68.min():.4f}, {in68.max():.4f}] /us;"
      f" 95% interval [{in95.min():.4f}, {in95.max():.4f}] /us -> tau_R > {1/in95.max():.0f} us (95%);"
      f" predicted Gamma_R = {1/29.5:.4f} /us; noise per point {s_pt:.4f}")
RABI_GAMMA = (Gbest, in68.min(), in68.max(), in95.max())

fig = plt.figure(figsize=(COL_W, 2.6))
ax, axr = data_fit_resid(fig, fig.add_gridspec(1, 1)[0])
tt = np.linspace(0, 2000, 4000)
ax.plot(t, P, "o", color=DATA_C, ms=2.3, label="data")
ax.plot(tt, rabi(tt, *p), "-", color=FIT_C, lw=0.8, label="damped-cosine fit")
ax.set_ylim(-0.1, 1.22)
ax.set_ylabel(r"centroid-normalized $P_1$")
ax.set_title(rf"Time Rabi: $f_R$ = {fR:.3f} MHz, $t_\pi$ = {1e3/(2*fR):.2f} ns")
ax.legend(loc="upper center", ncol=2, frameon=False)
axr.plot(t, r * 100, ".", color=DATA_C, ms=2.5)
axr.set_ylabel("resid. (%)")
axr.set_xlabel("drive pulse duration (ns)")
fig.align_ylabels()
save(fig, "fig4_rabi")

# ------------------------------------------------------------------ readout figure
fig = plt.figure(figsize=(PAGE_W, 2.6))
gs = fig.add_gridspec(1, 2, width_ratios=(1, 1.15), wspace=0.28)
axa = fig.add_subplot(gs[0])
axa.plot(zg.real * 1e6, zg.imag * 1e6, ".", ms=0.8, color="#1f77b4", alpha=0.35, rasterized=True)
axa.plot(ze.real * 1e6, ze.imag * 1e6, ".", ms=0.8, color="#ff7f0e", alpha=0.35, rasterized=True)
for mu, col, lab in [(mu0, DATA_C, r"$\ket{0}$ shots"), (mu1, FIT_C, r"$\ket{1}$ shots")]:
    axa.plot(mu.real * 1e6, mu.imag * 1e6, "x", color="k", ms=6, mew=1.4)
# separation line: perpendicular to u through the threshold point
zt = mu0 + thr * u
v = 1j * u
L = 3 * D
seg = np.array([zt - L * v, zt + L * v])
axa.plot(seg.real * 1e6, seg.imag * 1e6, "k--", lw=1)
axa.set_xlim(zg.real.min() * 1e6 - 10, ze.real.max() * 1e6 + 10)
lo = min(zg.imag.min(), ze.imag.min()) * 1e6
hi = max(zg.imag.max(), ze.imag.max()) * 1e6
axa.set_ylim(lo - 10, hi + 10)
axa.set_aspect("equal", adjustable="datalim")
axa.set_xlabel(r"$I$ ($\mu$V)")
axa.set_ylabel(r"$Q$ ($\mu$V)")
axa.set_title("(a) Single shots in the IQ plane (5000 per state)")
from matplotlib.lines import Line2D
axa.legend(handles=[Line2D([], [], ls="", marker="o", color="#1f77b4", label=r"prepared $|0\rangle$"),
                    Line2D([], [], ls="", marker="o", color="#ff7f0e", label=r"prepared $|1\rangle$"),
                    Line2D([], [], ls="", marker="x", color="k", label="centroids"),
                    Line2D([], [], ls="--", color="k", label="separation line")],
           loc="lower left", frameon=True, framealpha=0.9, fontsize=6.4)
axb = fig.add_subplot(gs[1])
bins = np.linspace(min(xg.min(), xe.min()), max(xg.max(), xe.max()), 120)
bw = bins[1] - bins[0]
axb.hist(xg * 1e6, bins * 1e6, color="#1f77b4", alpha=0.55, label=r"prepared $|0\rangle$")
axb.hist(xe * 1e6, bins * 1e6, color="#ff7f0e", alpha=0.55, label=r"prepared $|1\rangle$")
xx = np.linspace(bins[0], bins[-1], 600)
n = len(xg)
axb.plot(xx * 1e6, n * bw * ((1 - e0) * norm.pdf(xx, m0, s0) + e0 * norm.pdf(xx, m1, s1)), color=DATA_C, lw=1,
         label="Gaussian-mixture fit")
axb.plot(xx * 1e6, n * bw * ((1 - e1) * norm.pdf(xx, m1, s1) + e1 * norm.pdf(xx, m0, s0)), color=FIT_C, lw=1)
axb.axvline(thr * 1e6, color="k", ls="--", lw=0.9, label="threshold")
axb.set_yscale("log")
axb.set_ylim(0.8, 600)
axb.set_xlabel(r"signal along discrimination axis ($\mu$V)")
axb.set_ylabel("shots per bin")
axb.set_title(rf"(b) Projected histograms: $F_{{\rm RO}}$ = {F_RO:.3f}")
axb.legend(loc="upper center", frameon=False, fontsize=6.4, ncol=2)
save(fig, "fig5_readout")

# ------------------------------------------------------------------ pi train
pt = np.load(S3 / "part3_pi_train_raw.npz")
N, P1 = pt["N"].astype(float), pt["P1"]
nav = int(pt["n_avg"])
sP = np.sqrt(np.clip(P1 * (1 - P1), 1 / nav, None) / nav)


def train(N, A, p, C):
    return C - 0.5 * A * p**N * np.cos(np.pi * N)


q, cq = curve_fit(train, N, P1, p0=[0.85, 0.998, 0.5], sigma=sP, absolute_sigma=True,
                  bounds=([0, 0.9, 0], [1.5, 1, 1]))
eq = np.sqrt(np.diag(cq))
rt = (P1 - train(N, *q)) / sP
chi2 = np.sum(rt**2) / (len(N) - 3)
F, F_e = (1 + q[1]) / 2, eq[1] / 2
odd = N % 2 == 1
print(f"pi train: A = {q[0]:.3f}, p = {q[1]:.5f} +- {eq[1]:.5f}, C = {q[2]:.4f}, chi2_nu = {chi2:.2f};"
      f" F = {F:.5f} +- {F_e:.5f}, 1-F = {1-F:.2e}")
print(f"   even mean {P1[~odd].mean():.3f}, odd mean {P1[odd].mean():.3f}")
for nm, m in [("odd", odd), ("even", ~odd)]:
    k, ck = np.polyfit(N[m], P1[m], 1, w=1 / sP[m], cov="unscaled")
    print(f"   {nm} slope {k[0]*1e3:.2f} +- {np.sqrt(ck[0,0])*1e3:.2f} per 1000 pulses... (per pulse x1e-3)")
Cn = np.array([P1[i] - (P1[i - 1] + P1[i + 1]) / 2 for i in range(1, 40, 2)])
ratio = Cn[-3:].mean() / Cn[:3].mean()
print(f"   contrast late/early = {ratio:.3f} -> coherent error eps < {np.arccos(min(ratio - 0.03, 1))/38:.4f} rad")
# augmented model with a coherent rotation error eps per pulse: profile chi2 over eps
def train_eps(N, A, p, C, eps):
    return C - 0.5 * A * p**N * np.cos(np.pi * N) * np.cos(eps * N)
chi_min = None
eps_grid = np.linspace(0, 0.04, 161)
prof = []
for ep in eps_grid:
    g = lambda N, A, p, C: train_eps(N, A, p, C, ep)
    qq, _ = curve_fit(g, N, P1, p0=q, sigma=sP, absolute_sigma=True, bounds=([0, 0.9, 0], [1.5, 1, 1]))
    prof.append(np.sum(((P1 - g(N, *qq)) / sP) ** 2))
prof = np.array(prof)
eps_best = eps_grid[np.argmin(prof)]
eps95 = eps_grid[prof - prof.min() <= 2.71].max()       # one-sided 95% upper limit
print(f"   coherent-error fit: best eps = {eps_best:.4f} rad, chi2 improvement {prof[0]-prof.min():.2f};"
      f" one-sided 95% upper limit eps < {eps95:.4f} rad ({np.degrees(eps95):.2f} deg)")
from scipy.stats import chi2 as chi2dist
print(f"   3-parameter fit: chi2 = {chi2*(len(N)-3):.2f}, nu = {len(N)-3}, p-value = {chi2dist.sf(chi2*(len(N)-3), len(N)-3):.3f};"
      f" |resid| > 2 sigma: {np.sum(np.abs(rt) > 2)} of {len(N)}")
tg = 96e-3
for T1v, T2v in [(59.87, 19.57)]:
    print(f"   decoherence-limited 1-F = tg/6T1 + tg/3T2 = {tg/(6*T1v)+tg/(3*T2v):.2e}; contrast decay time t_pi/(1-p) = {96/(1-q[1])/1e3:.0f} us")

fig = plt.figure(figsize=(COL_W, 2.6))
ax, axr = data_fit_resid(fig, fig.add_gridspec(1, 1)[0])
ax.errorbar(N[~odd], P1[~odd], sP[~odd], fmt="o", color=DATA_C, ms=3, elinewidth=0.6, label=r"even $N$")
ax.errorbar(N[odd], P1[odd], sP[odd], fmt="s", color=ALT_C, ms=3, elinewidth=0.6, label=r"odd $N$")
NN = np.arange(41)
ax.plot(NN, train(NN, *q), "-", color=FIT_C, lw=0.5, alpha=0.6)
ax.plot(NN, q[2] + 0.5 * q[0] * q[1] ** NN, "--", color=FIT_C, lw=0.9, label=rf"fit envelope, $p$ = {q[1]:.4f}")
ax.plot(NN, q[2] - 0.5 * q[0] * q[1] ** NN, "--", color=FIT_C, lw=0.9)
ax.set_ylim(-0.02, 1.05)
ax.set_ylabel(r"$P(|1\rangle)$ (assigned)")
ax.set_title(rf"Repeated $\pi$ pulses: $F_{{\rm pop}}$ = {F:.5f}({F_e*1e5:.0f})")
ax.legend(loc="center right", frameon=True, framealpha=0.95, edgecolor="none")
axr.errorbar(N, rt, 1, fmt=".", color=DATA_C, ms=3, elinewidth=0.5)
axr.set_ylabel(r"resid. ($\sigma$)")
axr.set_xlabel(r"number of consecutive $\pi$ pulses $N$")
fig.align_ylabels()
save(fig, "fig6_pitrain")
