"""Figure: threshold for multiple fixed points of the IBMF equations (T = 0) multiplied by sqrt(log N), as a
function of N, for mu = 0 and mu = 0.27, compared with
  - the threshold for the loss of the P-property on the infinite tree, N f_P(1) = 1 (MFP_P_loss_table.npz);
  - the asymptotic value sqrt(I), with I_node(-mu) <= I <= I_link(-mu) (RMT_small_sigma.cost_I).
Usage: python MFP_asymptotics.py [fig_path]
"""
import sys
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import RMT_small_sigma as S

IBMF = ("/run/media/david/Data/Research/Ecology/Results/IBMF/IBMF_seq_RRG_T_0.000_lambda_0.000_PD_Lotka_Volterra_"
        "transitions_mult_fit_sigmoid_av0_0.5_dn_0.5_ninitconds_10_tol_1e-6_maxiter_10000_eps_0.000_mu_{:.3f}_c_3_"
        "damping_0.2_nseq_1.txt")
FIG = sys.argv[1] if len(sys.argv) > 1 else \
    "/run/media/david/Data/Research/Ecology/Notes/RMT asymptotics RRG/MFP_sigma_sqrtlogN_vs_N.pdf"


def p_loss_curve(mu, d, A=1.0):
    sel = (d["mu"] == mu) & (d["f"] > 0) & (d["f"] > 3 * d["df"])
    x, y = np.log(d["sigma"][sel]), np.log(d["f"][sel])
    w = d["f"][sel] / d["df"][sel]
    co = np.polyfit(x, y, 2, w=w)
    xs = np.linspace(x.min(), x.max(), 3000)
    ys = np.polyval(co, xs)
    Ns = np.exp(np.linspace(np.log(100), np.log(A / np.exp(ys.min())), 200))
    return Ns, np.exp(np.interp(np.log(A / Ns), ys, xs))


def main():
    d = np.load("MFP_P_loss_table.npz")
    mpl.rcParams.update({"font.family": "serif", "mathtext.fontset": "stix", "font.size": 11,
                         "xtick.direction": "in", "ytick.direction": "in",
                         "xtick.top": True, "ytick.right": True})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, mu, title in zip(axes, (0.0, 0.27), (r"(a) $\mu=0$", r"(b) $\mu=0.27$")):
        x = np.loadtxt(IBMF.format(mu))
        N, sc, err = x[:, 0], 0.5 * (x[:, 2] + x[:, 3]), 0.5 * (x[:, 3] - x[:, 2])
        L = np.sqrt(np.log(N))
        ax.errorbar(N, sc * L, yerr=err * L, fmt="o-", ms=4, color="C3", label="multiple fixed points (IBMF)")
        Ns, sP = p_loss_curve(mu, d)
        ax.plot(Ns, sP * np.sqrt(np.log(Ns)), "-", color="C0", lw=1.5, label=r"loss of P, tree: $Nf_P(1)=1$")
        if mu == 0:
            lo = hi = 1.0
        else:
            lo, hi = np.sqrt(S.cost_I(-mu, "node")[0]), np.sqrt(S.cost_I(-mu, "link")[0])
        ax.axhspan(lo - 0.002, hi + 0.002, color="k", alpha=0.6, lw=0)
        ax.text(2e2, hi + 0.02, r"$\sqrt{I}$, $N\to\infty$", fontsize=10)
        ax.set_xscale("log")
        ax.set_xlabel(r"$N$")
        ax.set_title(title)
        ax.set_xlim(80, 1.5e7)
    axes[0].set_ylabel(r"$\sigma_c\sqrt{\log N}$")
    axes[0].set_ylim(0.85, 1.15)
    axes[1].set_ylim(0.35, 1.25)
    axes[1].legend(loc="upper right", fontsize=9, frameon=False)
    axes[0].legend(loc="lower right", fontsize=9, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG)
    print("saved", FIG)


if __name__ == "__main__":
    main()
