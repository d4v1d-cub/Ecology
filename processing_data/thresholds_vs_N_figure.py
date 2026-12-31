"""Figure (replaces MFP_sigma_sqrtlogN_vs_N): thresholds of unbounded growth (UG) and of multiple fixed points
(MFP) of the T = 0 IBMF equations vs N, for the values of mu with data up to N = 2^23.

(a) UG, sigma_c vs 1/sqrt(log N); dashed lines: sqrt(I(mu)/log N) with I = (1 + mu)^2.
(b) MFP, sigma_c vs 1/sqrt(log N); dashed lines: sqrt(I_node(-mu)/log N) (lower bound; the upper bound
    sqrt(I_link(-mu)/log N) differs by less than 1%), and 1/sqrt(log N) for mu = 0.
(c), (d) the same, sigma_c sqrt(log N) vs N.
Insets: the infinite-tree thresholds, N f(1) = 1 for UG and N f_P(1) = 1 for MFP, from
tree_thresholds_vs_N.py (and MFP_asymptotics.p_loss_points for MFP at mu = 0 and 0.27).
IBMF thresholds: IBMF/thresholds_vs_N_fit.py.
Usage: python thresholds_vs_N_figure.py [fig_path]
"""
import os
import sys
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "IBMF"))
import thresholds_vs_N_fit as F  # noqa: E402
import MFP_asymptotics as A  # noqa: E402
DATA_DIR = "/run/media/david/Data/Research/Ecology/Results/RMT_asymptotics_RRG"   # data written/read by this script

FIG = sys.argv[1] if len(sys.argv) > 1 else \
    "/run/media/david/Data/Research/Ecology/Notes/RMT asymptotics RRG/Figures/thresholds_vs_N.pdf"
MUS = (0.0, 0.12, 0.21, 0.27)
COL = {0.0: "#3d3d3d", 0.12: "#257de0", 0.21: "#00a383", 0.27: "#f47230"}
I_UG = {m: (1 + m) ** 2 for m in MUS}
I_NODE = {0.0: 1.0, 0.12: 0.595362, 0.21: 0.325989, 0.27: 0.172727}   # I_node(-mu), RMT_small_sigma.cost_I
I_LINK = {0.0: 1.0, 0.12: 0.604426, 0.21: 0.330223, 0.27: 0.174501}   # I_link(-mu)


def tree_points(kind, mu):
    """(N, sigma, relative error of f) from N f = 1, for the points with f larger than 2 standard errors."""
    if kind == "P" and mu in (0.0, 0.27):
        P = A.p_loss_points(mu)
        return P[:, 0], P[:, 1], P[:, 2]
    path = os.path.join(DATA_DIR, f"tree_thresholds_vs_N_{kind}_mu_{mu:.2f}.npz")
    if not os.path.exists(path):
        return np.array([]), np.array([]), np.array([])
    d = np.load(path)
    ok = d["f"] > 2 * d["df"]
    f, df, s = d["f"][ok], d["df"][ok], d["sigma"][ok]
    o = np.argsort(1 / f)
    return 1 / f[o], s[o], (df / f)[o]


def style():
    mpl.rcParams.update({"font.family": "serif", "mathtext.fontset": "stix", "font.size": 11,
                         "xtick.direction": "in", "ytick.direction": "in",
                         "xtick.top": True, "ytick.right": True})


def top_axis(ax):
    top = ax.secondary_xaxis("top", functions=(lambda u: u, lambda u: u))
    Nt = np.array([1e2, 1e3, 1e4, 1e6])
    top.set_xticks(1 / np.sqrt(np.log(Nt)))
    top.set_xticklabels([r"$N=10^2$", r"$10^3$", r"$10^4$", r"$10^6$"], fontsize=8)
    top.tick_params(direction="in")


def main():
    style()
    d = F.load()
    fig, axes = plt.subplots(2, 2, figsize=(10, 8.6))
    xx = np.linspace(0, 0.5, 2)
    for col, (kind, coef, tkind) in enumerate((("UG", I_UG, "UG"), ("MFP", I_NODE, "P"))):
        ax, axN = axes[0, col], axes[1, col]
        insX = ax.inset_axes([0.1, 0.56, 0.38, 0.33]) if kind == "UG" else ax.inset_axes([0.1, 0.56, 0.38, 0.33])
        insN = axN.inset_axes([0.1, 0.07, 0.42, 0.33]) if kind == "UG" else axN.inset_axes([0.54, 0.6, 0.42, 0.33])
        for mu in MUS:
            c = COL[mu]
            r = F.thresholds(mu, kind, d=d)
            N, sc, err = r[:, 0], r[:, 1], r[:, 2]
            X, L = 1 / np.sqrt(np.log(N)), np.sqrt(np.log(N))
            a = np.sqrt(coef[mu])
            for axx in (ax, insX):
                axx.plot(xx, a * xx, "--", color=c, lw=1.1)
            for axx in (axN, insN):
                axx.axhline(a, ls="--", color=c, lw=1.1)
            ax.errorbar(X, sc, yerr=err, fmt="o", ms=4, color=c, label=rf"$\mu={mu:g}$")
            axN.errorbar(N, sc * L, yerr=err * L, fmt="o-", ms=4, lw=0.8, color=c)
            NT, sT, rel = tree_points(tkind, mu)
            if len(NT):
                XT = 1 / np.sqrt(np.log(NT))
                insX.errorbar(XT, sT, xerr=XT * rel / (2 * np.log(NT)), fmt="s", ms=3, mfc="white", mec=c,
                              ecolor=c, mew=1)
                insN.errorbar(NT, sT * np.sqrt(np.log(NT)), xerr=NT * rel, fmt="s-", ms=3, mfc="white", mec=c,
                              ecolor=c, color=c, mew=1, lw=0.7)
        title = "unbounded growth" if kind == "UG" else "multiple fixed points"
        ax.set_title(("(a) " if kind == "UG" else "(b) ") + title, fontsize=11)
        axN.set_title(("(c) " if kind == "UG" else "(d) ") + title, fontsize=11)
        ymax = 0.68
        for axx in (ax, insX):
            axx.set_xlim(0, 0.5)
            axx.set_ylim(0, ymax)
        ax.set_xlabel(r"$1/\sqrt{\log N}$")
        ax.set_ylabel(r"$\sigma_c$")
        top_axis(ax)
        if kind == "UG":
            ax.legend(loc="lower right", fontsize=9, frameon=False)
        else:
            ax.legend(loc="upper center", bbox_to_anchor=(0.63, 1.0), fontsize=9, frameon=False)
        txt = r"dashed: $(1+\mu)/\sqrt{\log N}$" if kind == "UG" else \
            r"dashed: $\sqrt{I_{\rm node}(-\mu)/\log N}$"
        ax.text(*((0.46, 0.27) if kind == "UG" else (0.6, 0.05)), txt, transform=ax.transAxes, fontsize=9,
                color="0.25")
        txtN = r"dashed: $1+\mu$" if kind == "UG" else r"dashed: $\sqrt{I_{\rm node}(-\mu)}$"
        if kind == "UG":
            axN.legend(*ax.get_legend_handles_labels(), loc="lower right", fontsize=9, frameon=False)
            axN.text(0.6, 0.36, txtN, transform=axN.transAxes, fontsize=9, color="0.25")
        else:
            axN.legend(*ax.get_legend_handles_labels(), loc="upper left", fontsize=9, frameon=False)
            axN.text(0.03, 0.11, txtN, transform=axN.transAxes, fontsize=9, color="0.25")
        insX.set_xlabel(r"$1/\sqrt{\log N}$", fontsize=8, labelpad=1)
        insX.set_ylabel(r"$\sigma$", fontsize=8, labelpad=1)
        for axx in (axN, insN):
            axx.set_xscale("log")
            axx.set_xlim(30, 2e7)
        if kind == "UG":
            axN.set_ylim(0.45, 1.62)
            insN.set_ylim(0.9, 1.75)
        else:
            axN.set_ylim(0.35, 1.75)
            insN.set_ylim(0.35, 1.4)
        axN.set_xlabel(r"$N$")
        axN.set_ylabel(r"$\sigma_c\sqrt{\log N}$")
        insN.set_xlabel(r"$N$", fontsize=8, labelpad=1)
        insN.set_ylabel(r"$\sigma\sqrt{\log N}$", fontsize=8, labelpad=1)
        insN.text(0.97, 0.88, "tree", transform=insN.transAxes, ha="right", fontsize=8)
        insX.text(0.95, 0.06, "tree", transform=insX.transAxes, ha="right", fontsize=8)
        for axx in (insX, insN):
            axx.tick_params(labelsize=7, direction="in", top=True, right=True)
    fig.tight_layout()
    fig.savefig(FIG)
    fig.savefig("/tmp/claude-1000/s/954527091423/scratchpad/thresholds_vs_N.png", dpi=130)
    print("saved", FIG)


if __name__ == "__main__":
    main()
