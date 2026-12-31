"""Figure: threshold for multiple fixed points of the IBMF equations (T = 0) for mu = 0 and mu = 0.27,
compared with
  - the threshold for the loss of positive definiteness of S_+ on the infinite tree (lower bound for the
    loss of the P-property), N f_P(1) = 1: each computed (sigma, f_P) gives the point N = 1/f_P
    (MFP_P_loss_table.npz and MFP_P_loss_table_ext.npz), no fit;
  - the asymptotic bounds sqrt(I_node(-mu)/log N) and sqrt(I_link(-mu)/log N) (RMT_small_sigma.cost_I).
Main panels: sigma vs 1/sqrt(log N), where the asymptotics are straight lines through the origin.
Insets: sigma sqrt(log N) vs N.
Usage: python MFP_asymptotics.py [fig_path]
"""
import sys
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import RMT_small_sigma as S
import os
DATA_DIR = "/run/media/david/Data/Research/Ecology/Results/RMT_asymptotics_RRG"   # data written/read by this script

IBMF = ("/run/media/david/Data/Research/Ecology/Results/IBMF/IBMF_seq_RRG_T_0.000_lambda_0.000_PD_Lotka_Volterra_"
        "transitions_mult_fit_sigmoid_av0_0.5_dn_0.5_ninitconds_10_tol_1e-6_maxiter_10000_eps_0.000_mu_{:.3f}_c_3_"
        "damping_0.2_nseq_1.txt")
FIG = sys.argv[1] if len(sys.argv) > 1 else \
    "/run/media/david/Data/Research/Ecology/Notes/RMT asymptotics RRG/Figures/MFP_sigma_sqrtlogN_vs_N.pdf"


def p_loss_points(mu):
    """(N, sigma, dN/N) from N f_P(1) = 1 at each computed sigma with f_P > its standard error.
    Where a sigma was computed twice, the value with the smaller error is kept, and the pooled value of
    the population-size study replaces both."""
    rows = {}
    for path in ("MFP_P_loss_table.npz", "MFP_P_loss_table_ext.npz"):
        d = np.load(os.path.join(DATA_DIR, path))
        for m, s, f, df in zip(d["mu"], d["sigma"], d["f"], d["df"]):
            if m == mu and f > df:
                k = round(float(s), 4)
                if k not in rows or df / f < rows[k][2]:
                    rows[k] = (1.0 / f, s, df / f)
    # points of the population-size study (MFP_P_loss_M_check.txt): weighted mean over all the
    # independent populations (M = 1e5 to 1e8), error inflated by sqrt(chi2/dof) when it exceeds 1
    d = np.loadtxt(os.path.join(DATA_DIR, "MFP_P_loss_M_check.txt"))
    d = d[d[:, 0] == mu]
    for sg in np.unique(d[:, 1]):
        r = d[d[:, 1] == sg]
        f, df = r[:, 4], r[:, 5]
        w = 1 / df ** 2
        m = (f * w).sum() / w.sum()
        chi = (((f - m) / df) ** 2).sum() / (len(f) - 1)
        rows[round(float(sg), 4)] = (1.0 / m, sg, np.sqrt(max(chi, 1.0) / w.sum()) / m)
    return np.array(sorted(rows.values(), key=lambda r: r[0]))


def main():
    mpl.rcParams.update({"font.family": "serif", "mathtext.fontset": "stix", "font.size": 11,
                         "xtick.direction": "in", "ytick.direction": "in",
                         "xtick.top": True, "ytick.right": True})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    for ax, mu, title in zip(axes, (0.0, 0.27), (r"(a) $\mu=0$", r"(b) $\mu=0.27$")):
        x = np.loadtxt(IBMF.format(mu))
        N, sc, err = x[:, 0], 0.5 * (x[:, 2] + x[:, 3]), 0.5 * (x[:, 3] - x[:, 2])
        P = p_loss_points(mu)
        NP, sP, rel = P[:, 0], P[:, 1], P[:, 2]
        if mu == 0:
            lo = hi = 1.0
        else:
            lo, hi = S.cost_I(-mu, "node")[0], S.cost_I(-mu, "link")[0]
        # main panel: sigma vs 1/sqrt(log N)
        X = 1 / np.sqrt(np.log(N))
        XP = 1 / np.sqrt(np.log(NP))
        dXP = XP * rel / (2 * np.log(NP))
        xx = np.linspace(0, 0.5, 2)
        ax.plot(xx, np.sqrt(hi) * xx, ":", color="0.4", lw=1.4)
        ax.plot(xx, np.sqrt(lo) * xx, "--", color="0.5", lw=1.4)
        ax.errorbar(X, sc, yerr=err, fmt="o", ms=4, color="C3", label="multiple fixed points (IBMF)")
        ax.errorbar(XP, sP, xerr=dXP, fmt="s-", ms=4, lw=1, color="C0",
                    label=r"lower bound, tree: $Nf_P(1)=1$")
        ax.set_xlim(0, 0.5)
        ax.set_ylim(0, 0.62 if mu == 0 else 0.6)
        ax.set_xlabel(r"$1/\sqrt{\log N}$")
        ax.set_ylabel(r"$\sigma_c$")
        ax.set_title(title)
        ang = np.degrees(np.arctan(np.sqrt(lo) * 0.5 / (0.62 if mu == 0 else 0.6) * 4.4 / 4.6))
        lab = (r"$\sqrt{I/\log N}$, $I=1$" if mu == 0 else
               r"$\sqrt{I_{\rm node}(-\mu)/\log N}\simeq\sqrt{I_{\rm link}(-\mu)/\log N}$")
        ax.text(0.03, np.sqrt(lo) * 0.03 + 0.012, lab, color="0.3", fontsize=9, rotation=ang,
                rotation_mode="anchor")
        ax.legend(loc="lower right", bbox_to_anchor=(1.0, -0.02), fontsize=8.5, frameon=False, handlelength=1.5)
        # top axis with N
        top = ax.secondary_xaxis("top", functions=(lambda u: u, lambda u: u))
        Nt = np.array([1e2, 1e3, 1e4, 1e6])
        top.set_xticks(1 / np.sqrt(np.log(Nt)))
        top.set_xticklabels([r"$N=10^2$", r"$10^3$", r"$10^4$", r"$10^6$"], fontsize=8)
        top.tick_params(direction="in")
        # inset: sigma sqrt(log N) vs N
        ins = ax.inset_axes([0.15, 0.55, 0.4, 0.33])
        L, LP = np.sqrt(np.log(N)), np.sqrt(np.log(NP))
        ins.errorbar(N, sc * L, yerr=err * L, fmt="o-", ms=2.5, lw=0.8, color="C3")
        ins.plot(NP, sP * LP, "s-", ms=2.5, lw=0.8, color="C0")
        ins.axhline(np.sqrt(lo), ls="--", color="0.5", lw=1)
        if hi != lo:
            ins.axhline(np.sqrt(hi), ls=":", color="0.4", lw=1)
        ins.set_xscale("log")
        ins.set_xlim(30, 3e7)
        ins.set_ylim((0.9, 1.15) if mu == 0 else (0.38, 0.7))
        ins.set_xlabel(r"$N$", fontsize=8, labelpad=1)
        ins.set_ylabel(r"$\sigma_c\sqrt{\log N}$", fontsize=8, labelpad=2)
        ins.tick_params(labelsize=7, direction="in", top=True, right=True)
    fig.tight_layout()
    fig.savefig(FIG)
    print("saved", FIG)
    for mu in (0.0, 0.27):
        P = p_loss_points(mu)
        print(mu, [(f"{n:.3g}", round(s * np.sqrt(np.log(n)), 3), round(r, 2)) for n, s, r in P])


if __name__ == "__main__":
    main()
