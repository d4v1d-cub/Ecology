"""Phase diagram in the rescaled variable sigma_hat = sigma sqrt(log N), RRG with c = 3.

Asymptotic lines (N -> infinity):
  - unbounded growth (UG): sigma_hat = 1 + mu for mu >= 0, sqrt(I_node(mu)) for -1/c < mu < 0,
    and sigma_hat = 0 for mu <= -1/c (the mean couplings alone give unbounded growth on the RRG);
  - multiple fixed points (MFP), 0 <= mu <= mu* = 1/(2 sqrt(c-1)): between sqrt(I_node(-mu))
    (lower bound, loss of the P-property) and sqrt(I_link(-mu)) (upper bound); sigma_hat = 0 for
    mu > mu*. For mu < 0 the MFP threshold coincides with the UG threshold.
Points: measured thresholds multiplied by sqrt(log N) at the largest available N.
"""
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import RMT_small_sigma as S
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "IBMF"))
import thresholds_vs_N_fit as F  # noqa: E402

c = 3
MU_STAR = 1 / (2 * np.sqrt(c - 1))
MU_RRG = -1 / c
IBMF = ("/run/media/david/Data/Research/Ecology/Results/IBMF/IBMF_seq_RRG_T_0.000_lambda_0.000_PD_"
        "Lotka_Volterra_summary_av0_0.5_dn_0.5_ninitconds_10_tol_1e-6_maxiter_10000_eps_0.000_N_{}_c_3_"
        "damping_0.2_nseq_1.txt")
ODE = ("/run/media/david/Data/Research/Ecology/Langevin/Results/Lotka-Volterra_transition_div_fit_sigmoid_"
       "epsilon_0.0_Partially_AsymGauss_lambda_1e-06_tol_1e-08_N_{}_c_3.00_T_0.0.txt")
OUT = "/run/media/david/Data/Research/Ecology/Notes/RMT asymptotics RRG/Figures/phase_diagram_rescaled"

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2 = "#1a1a1a", "#6b6b6b"


def radial_cost(mu, centre):
    """I_centre(mu); the radial minimisation depends on |mu| only, and I = 1 at mu = 0."""
    return 1.0 if mu == 0 else S.cost_I(mu, centre)[0]


def midpoint(s, f):
    """Midpoint of a logistic fitted to the fraction f(sigma); None when f does not cross 1/2."""
    from scipy.optimize import curve_fit
    from scipy.special import expit
    if f.max() < 0.5 or f.min() > 0.5:
        return np.nan
    p, _ = curve_fit(lambda x, a, b: expit((x - a) / b), s, f,
                     p0=[s[np.argmin(abs(f - 0.5))], 0.02], maxfev=20000)
    return p[0]


def crossing(s, f):
    """sigma where the fraction f crosses 1/2, by linear interpolation."""
    i = np.where((f[:-1] < 0.5) & (f[1:] >= 0.5))[0]
    if len(i) == 0:
        return np.nan
    i = i[0]
    return s[i] + (0.5 - f[i]) * (s[i + 1] - s[i]) / (f[i + 1] - f[i])


def ibmf_mfp(N):
    d = pd.read_csv(IBMF.format(N), sep=r"\s+", comment="#", header=None,
                    na_values=["nodata"]).values.astype(float)
    out = []
    for mu in np.unique(np.round(d[:, 0], 3)):
        r = d[np.isclose(d[:, 0], mu)]
        r = r[np.argsort(r[:, 1])]
        if len(r) >= 4:
            try:
                m = midpoint(r[:, 1], r[:, 5] / r[:, 11])
            except RuntimeError:
                m = crossing(r[:, 1], r[:, 5] / r[:, 11])
            out.append((mu, m))
    return np.array(out)


def main():
    # asymptotic lines
    mu_neg = np.linspace(MU_RRG, 0, 120)
    ug_neg = np.sqrt([radial_cost(m, "node") for m in mu_neg])
    mu_pos = np.linspace(0, 0.42, 50)
    ug_pos = 1 + mu_pos
    mu_m = np.linspace(0, MU_STAR - 1e-4, 120)
    mfp_lo = np.sqrt([radial_cost(-m, "node") for m in mu_m])
    mfp_hi = np.sqrt([radial_cost(-m, "link") for m in mu_m])
    star = 1 + np.sqrt(c) * mu_neg

    # data at the largest available N
    N15 = 2 ** 15
    ode = np.loadtxt(ODE.format(N15), usecols=(0, 1))
    mfp15 = ibmf_mfp(N15)
    mfp15 = mfp15[(mfp15[:, 0] >= 0) & np.isfinite(mfp15[:, 1])]
    N23 = 2 ** 23
    # N = 2^23: thresholds of IBMF/thresholds_vs_N_fit.py (maximum-likelihood logistic fit)
    d = F.load()
    big, bigUG = [], []
    for mu in (0.0, 0.12, 0.21, 0.27):
        for kind, lst in (("MFP", big), ("UG", bigUG)):
            r = F.thresholds(mu, kind, d=d)
            r = r[r[:, 0] == N23]
            if len(r):
                lst.append((mu, r[0, 1]))
    big, bigUG = np.array(big), np.array(bigUG)
    s15, s23 = np.sqrt(np.log(N15)), np.sqrt(np.log(N23))

    mpl.rcParams.update({"font.family": "serif", "mathtext.fontset": "stix", "font.size": 11,
                         "xtick.direction": "in", "ytick.direction": "in",
                         "xtick.top": True, "ytick.right": True})
    fig, ax = plt.subplots(figsize=(6.4, 4.6))

    # phases (asymptotic): shading under the lines
    ug_all_mu = np.concatenate([[-0.42, MU_RRG], mu_neg, mu_pos])
    ug_all = np.concatenate([[0, 0], ug_neg, ug_pos])
    ax.fill_between(ug_all_mu, ug_all, 2.0, color=ORANGE, alpha=0.10, lw=0)
    mfp_mu = np.concatenate([mu_m, [MU_STAR, 0.42]])
    mfp_line = np.concatenate([mfp_lo, [0, 0]])
    ax.fill_between(mfp_mu, mfp_line, 1 + mfp_mu, color=BLUE, alpha=0.10, lw=0)

    # asymptotic lines
    ax.plot(mu_neg, ug_neg, color=ORANGE, lw=2, label=r"UG, $\sqrt{I(\mu)}$ (infinite tree)")
    ax.plot(mu_pos, ug_pos, color=ORANGE, lw=2)
    ax.plot([MU_RRG, MU_RRG], [0, ug_neg[0]], color=ORANGE, lw=2)
    ax.plot(mu_neg, star, color=INK2, lw=1, ls=":")
    ax.text(-0.415, 0.55, r"star, $1+\mu\sqrt{c}$", color=INK2, fontsize=8)
    ax.plot(mu_m, mfp_lo, color=BLUE, lw=2, label=r"MFP, $\sqrt{I_{\rm node}(-\mu)}$ (lower bound)")
    ax.plot(mu_m, mfp_hi, color=BLUE, lw=1, ls="--", label=r"MFP, $\sqrt{I_{\rm link}(-\mu)}$ (upper bound)")
    ax.plot([MU_STAR, 0.42], [0, 0], color=BLUE, lw=2)

    # data
    ax.plot(ode[:, 0], ode[:, 1] * s15, "o", ms=4, mfc="white", mec=ORANGE, mew=1.2,
            label=r"UG, ODE, $N=2^{15}$")
    ax.plot(mfp15[:, 0], mfp15[:, 1] * s15, "s", ms=4, mfc="white", mec=BLUE, mew=1.2,
            label=r"MFP, IBMF, $N=2^{15}$")
    ax.plot(bigUG[:, 0], bigUG[:, 1] * s23, "o", ms=6, color=ORANGE, mec="white", mew=1,
            label=r"UG, IBMF, $N=2^{23}$")
    ax.plot(big[:, 0], big[:, 1] * s23, "s", ms=6, color=BLUE, mec="white", mew=1,
            label=r"MFP, IBMF, $N=2^{23}$")

    ax.text(-0.12, 0.25, "unique fixed point", ha="center", color=INK, fontsize=10)
    ax.text(0.31, 0.95, "multiple\nfixed points", ha="center", color=BLUE, fontsize=10)
    ax.text(-0.27, 1.05, "unbounded\ngrowth", ha="center", color=ORANGE, fontsize=10)
    ax.annotate(r"$-1/c$", (MU_RRG, 0), (MU_RRG + 0.005, 0.06), fontsize=9, color=INK2)
    ax.annotate(r"$\mu^*$", (MU_STAR, 0), (MU_STAR - 0.035, 0.06), fontsize=9, color=INK2)

    ax.set_xlim(-0.42, 0.42)
    ax.set_ylim(0, 1.9)
    ax.set_xlabel(r"$\mu$")
    ax.set_ylabel(r"$\hat\sigma=\sigma\sqrt{\log N}$")
    ax.legend(fontsize=7.5, loc="upper left", frameon=False)
    fig.tight_layout()
    fig.savefig(OUT + ".pdf")
    fig.savefig("/tmp/claude-1000/s/954527091423/scratchpad/phase_diagram_rescaled.png", dpi=150)
    print("N=2^23 MFP:", big * [1, s23])
    print("N=2^23 UG:", bigUG * [1, s23])


if __name__ == "__main__":
    main()
