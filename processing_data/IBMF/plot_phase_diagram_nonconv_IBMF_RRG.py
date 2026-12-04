__author__ = 'david'

"""
Phase diagram of the gLV model on random regular graphs (c=3, T=0, eps=0) from IBMF (damping
0.2), with the region where IBMF neither converges nor diverges in most graphs.

Input: the outcome tables written by ibmf_outcomes_T0_RRG.py, for two data sets
  multi : 10 random initial conditions per graph (avn_0=0.5, dn=0.5), one update sequence
  single: one initial condition (avn_0=0.08), 10 update sequences
and the transition lines
  sigma_SFP(mu): last sigma where IBMF reaches the same fixed point from all initial conditions
                 in more than half of the graphs (multi set, "transitions_mult" files, column 2)
  sigma_UG(mu) : first sigma where IBMF does not converge (diverges or reaches max_iter) in at
                 least half of the graphs (column 3 of the "transitions_div" files of the single
                 set for N <= 4096 and of the multi set for larger N)

Shaded cells: points where p_nc = P(no convergence within max_iter, no divergence) is larger
than both p_conv and p_div, in either data set.
"""

import os
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

PATH_IBMF = "/run/media/david/Data/Research/Ecology/Results/IBMF"
PATH_FIG = "/run/media/david/Data/Research/Ecology/Results/Plots_RRG"


def outcomes_file(which, N):
    return f"{PATH_IBMF}/IBMF_T0_RRG_outcomes_{which}_eps_0.000_N_{N}_c_3_damping_0.2.txt"


def transition_file(kind, N):
    if kind == "div" and N <= 4096:
        return f"{PATH_IBMF}/IBMF_T0_seq_RRG_PD_Lotka_Volterra_transitions_div_av0_0.08_tol_1e-6_maxiter_10000_eps_0.000_N_{N}_c_3_damping_0.2_nseq_10.txt"
    return (f"{PATH_IBMF}/IBMF_seq_RRG_T_0.000_lambda_0.000_PD_Lotka_Volterra_transitions_{kind}_av0_0.5_dn_0.5_"
            f"ninitconds_10_tol_1e-6_maxiter_10000_eps_0.000_N_{N}_c_3_damping_0.2_nseq_1.txt")


def read_transition(kind, N, col):
    t = {}
    with open(transition_file(kind, N)) as f:
        for line in f:
            x = line.split()
            if x:
                t[round(float(x[0]), 3)] = float(x[col])
    mus = np.array(sorted(t))
    return mus, np.array([t[m] for m in mus])


def cell_edges(values, max_half):
    v = np.asarray(values)
    lo, hi = np.empty_like(v), np.empty_like(v)
    for i in range(len(v)):
        dl = (v[i] - v[i - 1]) / 2 if i > 0 else None
        dh = (v[i + 1] - v[i]) / 2 if i < len(v) - 1 else None
        if dl is None:
            dl = dh if dh is not None else max_half
        if dh is None:
            dh = dl
        lo[i], hi[i] = v[i] - min(dl, max_half), v[i] + min(dh, max_half)
    return lo, hi


def load(which, N, nmin):
    fn = outcomes_file(which, N)
    if not os.path.exists(fn):
        return None
    d = np.loadtxt(fn, comments="#", ndmin=2)
    d = d[d[:, 2] >= nmin]
    n = d[:, 2]
    return dict(mu=d[:, 0], sig=d[:, 1], conv=d[:, 3] / n, nc=d[:, 4] / n, div=d[:, 5] / n)


def plot(N_panels, nmin, fname, zoom_N=(), zoom_x=(0.30, 0.37), zoom_y=(0, 0.30)):
    plt.rcParams.update({
        "font.family": "serif", "mathtext.fontset": "stix", "font.serif": ["STIX Two Text", "STIXGeneral", "DejaVu Serif"],
        "font.size": 10, "axes.labelsize": 11, "legend.fontsize": 8,
        "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    })
    c_sfp, c_ug, c_nc, c_pts = "#2166ac", "#b2182b", "#f2c45a", "#9a9a9a"
    panels = [(N, (-0.35, 0.37), (0, 0.85)) for N in N_panels] + [(N, zoom_x, zoom_y) for N in zoom_N]
    nrow = (len(panels) + 1) // 2
    fig, axes = plt.subplots(nrow, 2, figsize=(7.0, 2.7 * nrow))
    axes = axes.ravel()
    letters = "abcdefghij"
    for ip, (N, xlim, ylim) in enumerate(panels):
        ax = axes[ip]
        zoom = ip >= len(N_panels)
        mu_ug, sig_ug = read_transition("div", N, 2)
        mu_sfp, sig_sfp = read_transition("mult", N, 1)
        for which, marker in (("multi", "."), ("single", "+")):
            D = load(which, N, nmin)
            if D is None:
                continue
            mu_grid = np.unique(np.round(D["mu"], 3))
            mlo, mhi = cell_edges(mu_grid, 0.015)
            for j, m in enumerate(mu_grid):
                sel = np.round(D["mu"], 3) == m
                order = np.argsort(D["sig"][sel])
                s = D["sig"][sel][order]
                dom = (D["nc"][sel] > np.maximum(D["conv"][sel], D["div"][sel]))[order]
                slo, shi = cell_edges(s, 0.01)
                for k in np.where(dom)[0]:
                    ax.add_patch(plt.Rectangle((mlo[j], slo[k]), mhi[j] - mlo[j], shi[k] - slo[k],
                                               facecolor=c_nc, edgecolor="none", zorder=1))
                ax.plot(np.full(len(s), m), s, marker, ms=(3 if zoom else 1.5) if marker == "." else (3 if zoom else 2),
                        mew=0.4, color=c_pts, lw=0, zorder=2)
        ax.plot(mu_sfp, sig_sfp, "o-", color=c_sfp, ms=3, lw=1.2, zorder=3)
        ax.plot(mu_ug, sig_ug, "s-", color=c_ug, ms=3, lw=1.2, zorder=3)
        ax.set_title(f"({letters[ip]}) $N={N}$" + (" (enlarged)" if zoom else ""), fontsize=10)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_xlabel(r"$\mu$")
        if ip % 2 == 0:
            ax.set_ylabel(r"$\sigma$")
        handles = [Line2D([], [], color=c_sfp, marker="o", ms=3, lw=1.2, label=r"$\sigma_{\rm SFP}(\mu)$"),
                   Line2D([], [], color=c_ug, marker="s", ms=3, lw=1.2, label=r"$\sigma_{\rm UG}(\mu)$"),
                   Patch(facecolor=c_nc, label=r"$p_{\rm nc}>p_{\rm conv},\,p_{\rm div}$"),
                   Line2D([], [], color=c_pts, marker=".", ms=4, lw=0, label="10 initial conditions"),
                   Line2D([], [], color=c_pts, marker="+", ms=4, mew=0.6, lw=0, label="1 initial condition")]
        if zoom:
            ax.legend(handles=handles, loc="upper right", frameon=True, framealpha=1, edgecolor="none",
                      handlelength=1.6, borderaxespad=0.3)
        else:
            ax.legend(handles=handles, loc="upper left", ncol=2, frameon=False, handlelength=1.6,
                      columnspacing=1.0, borderaxespad=0.3)
    for ax in axes[len(panels):]:
        ax.set_visible(False)
    fig.tight_layout()
    os.makedirs(PATH_FIG, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(f"{PATH_FIG}/{fname}.{ext}", dpi=300)
        print(f"Saved {PATH_FIG}/{fname}.{ext}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--N", nargs="+", default=["1024", "2048", "4096", "8192", "16384", "32768"])
    parser.add_argument("--zoom", nargs="*", default=["2048", "4096"])
    parser.add_argument("--nmin", type=int, default=100)
    parser.add_argument("--name", default="Phase_diagram_RRG_c3_T0_IBMF_nonconvergence")
    args = parser.parse_args()
    plot([int(N) for N in args.N], args.nmin, args.name, zoom_N=[int(N) for N in args.zoom])


if __name__ == "__main__":
    main()
