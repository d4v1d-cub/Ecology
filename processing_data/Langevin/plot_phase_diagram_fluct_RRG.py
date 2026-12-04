__author__ = 'david'

"""
Phase diagram of the gLV model on random regular graphs (c=3, T=0, epsilon=0) from the
Langevin simulations, with the region where non-equilibrated, non-divergent runs dominate.

Outcome of one graph (one line of a *_Phase_Diagram*.txt file):
    div          : an abundance diverged
    conv_single  : no divergence, all initial conditions at the same point, both recorded
                   trajectories passed the equilibrium test
    conv_multi   : no divergence, distinct final points, both recorded trajectories passed
                   the equilibrium test
    fluc_single  : as conv_single, but at least one recorded trajectory reached t_max without
                   passing the equilibrium test
    fluc_multi   : as conv_multi, but at least one recorded trajectory reached t_max without
                   passing the equilibrium test

Step 1 (--recompute) writes one table per N with these counts, pooling all files that hold the
same (mu, sigma). Step 2 plots the transition lines and shades the points where
P_fluc = P(fluc_single) + P(fluc_multi) is larger than both P_conv and P_div.
"""

import os
import re
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

PATH_RAW = "/run/media/david/Data/Research/Ecology/Langevin/Results/AllData/T0"
PATH_RES = "/run/media/david/Data/Research/Ecology/Langevin/Results"
PATH_FIG = "/run/media/david/Data/Research/Ecology/Results/Plots_RRG"
TAG = "epsilon_0.0_Partially_AsymGauss_lambda_1e-06_tol_1e-08"
CATS = ["div", "conv_single", "conv_multi", "fluc_single", "fluc_multi"]


def outcomes_file(N):
    return f"{PATH_RES}/Lotka-Volterra_outcomes_{TAG}_N_{N}_c_3.00_T_0.0.txt"


def classify_line(s):
    # 12 columns: Extraction Num_Measure Seed t_max first_eq second_eq av_ext1 av_ext2
    #             divergence divergent_abundance multi_eq dist_max
    # 13 columns: Extraction Num_Measure Seed t_end t_max first_eq second_eq av_ext1 av_ext2
    #             divergence multi_eq dist_max computation_time
    if len(s) == 12:
        e1, e2, div, mul = s[4], s[5], s[8], s[10]
    elif len(s) == 13:
        e1, e2, div, mul = s[5], s[6], s[9], s[10]
    else:
        return None
    if div == "1":
        return "div"
    conv = (e1 == "1" and e2 == "1")
    if mul == "1":
        return "conv_multi" if conv else "fluc_multi"
    return "conv_single" if conv else "fluc_single"


def compute_outcomes(N_list):
    pat = re.compile(rf"Lotka-Volterra_{re.escape(TAG)}_N_(\d+)_c_3\.00_mu_(-?[\d.]+)_sigma_([\d.]+)_T_0\.0_Phase_Diagrama?\.txt$")
    counts = {}
    for fn in os.listdir(PATH_RAW):
        m = pat.match(fn)
        if not m or m.group(1) not in N_list:
            continue
        key = (int(m.group(1)), round(float(m.group(2)), 3), round(float(m.group(3)), 3))
        c = counts.setdefault(key, dict.fromkeys(CATS, 0))
        with open(os.path.join(PATH_RAW, fn)) as f:
            for line in f:
                if line.startswith("#"):
                    continue
                cat = classify_line(line.split())
                if cat is not None:
                    c[cat] += 1
    for N in N_list:
        keys = sorted(k for k in counts if k[0] == int(N))
        with open(outcomes_file(N), "w") as fout:
            fout.write("#mu sigma nsamples " + " ".join(CATS) + "\n")
            for k in keys:
                c = counts[k]
                n = sum(c.values())
                if n > 0:
                    fout.write(f"{k[1]:.3f} {k[2]:.3f} {n} " + " ".join(str(c[x]) for x in CATS) + "\n")
        print(f"Wrote {outcomes_file(N)}")


def read_transition(kind, N, col):
    t = {}
    with open(f"{PATH_RES}/Lotka-Volterra_transition_{kind}_{TAG}_N_{N}_c_3.00_T_0.0.txt") as f:
        for line in f:
            x = line.split()
            if x:
                t[round(float(x[0]), 3)] = float(x[col])
    mus = np.array(sorted(t))
    return mus, np.array([t[m] for m in mus])


def cell_edges(values, max_half):
    """Edges of the cell around each sorted value: midpoints to the neighbours, at most max_half away."""
    v = np.asarray(values)
    lo = np.empty_like(v)
    hi = np.empty_like(v)
    for i in range(len(v)):
        dl = (v[i] - v[i - 1]) / 2 if i > 0 else None
        dh = (v[i + 1] - v[i]) / 2 if i < len(v) - 1 else None
        if dl is None:
            dl = dh if dh is not None else max_half
        if dh is None:
            dh = dl
        lo[i] = v[i] - min(dl, max_half)
        hi[i] = v[i] + min(dh, max_half)
    return lo, hi


def plot(N_panels, nmin, fname, zoom_N=(), zoom_x=(0.30, 0.37), zoom_y=(0, 0.30)):
    plt.rcParams.update({
        "font.family": "serif", "mathtext.fontset": "stix", "font.serif": ["STIX Two Text", "STIXGeneral", "DejaVu Serif"],
        "font.size": 10, "axes.labelsize": 11, "legend.fontsize": 8,
        "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    })
    c_sfp, c_ug, c_fluc, c_pts = "#2166ac", "#b2182b", "#f2c45a", "#9a9a9a"
    panels = [(N, (-0.35, 0.37), (0, 0.65)) for N in N_panels] + [(N, zoom_x, zoom_y) for N in zoom_N]
    nrow = (len(panels) + 1) // 2
    fig, axes = plt.subplots(nrow, 2, figsize=(7.0, 2.7 * nrow))
    axes = axes.ravel()
    letters = "abcdefghij"
    for ip, (N, xlim, ylim) in enumerate(panels):
        ax = axes[ip]
        data = np.loadtxt(outcomes_file(N), comments="#")
        mu, sig, n = data[:, 0], data[:, 1], data[:, 2]
        div, cs, cm, fs, fm = (data[:, 3 + i] / n for i in range(5))
        p_conv, p_fluc = cs + cm, fs + fm
        ok = n >= nmin
        mu_ug, sig_ug = read_transition("div", N, 2)     # min sigma with P_div >= 1/2
        mu_sfp, sig_sfp = read_transition("mult", N, 1)  # max sigma with P_SFP > 1/2
        ug_of = dict(zip(np.round(mu_ug, 3), sig_ug))
        zoom = ip >= len(N_panels)

        # shaded cells
        mu_grid = np.unique(np.round(mu[ok], 3))
        mlo, mhi = cell_edges(mu_grid, 0.015)
        for j, m in enumerate(mu_grid):
            sel = ok & (np.round(mu, 3) == m)
            s = sig[sel]
            order = np.argsort(s)
            s = s[order]
            dom = (p_fluc[sel] > np.maximum(p_conv[sel], div[sel]))[order]
            slo, shi = cell_edges(s, 0.01)
            for k in np.where(dom)[0]:
                ax.add_patch(plt.Rectangle((mlo[j], slo[k]), mhi[j] - mlo[j], shi[k] - slo[k],
                                           facecolor=c_fluc, edgecolor="none", zorder=1))
            # sampled points below the UG line, or all of them where no UG line exists
            below = s <= ug_of.get(m, np.inf) + 1e-9
            if below.any():
                ax.plot(np.full(below.sum(), m), s[below], ".", ms=3 if zoom else 1.5, color=c_pts, zorder=2)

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
                   Patch(facecolor=c_fluc, label=r"$p_{\rm fluc}>p_{\rm conv},\,p_{\rm div}$"),
                   Line2D([], [], color=c_pts, marker=".", ms=4, lw=0, label="simulated")]
        if zoom:
            ax.legend(handles=handles, loc="upper right", frameon=True, framealpha=1, edgecolor="none",
                      handlelength=1.6, borderaxespad=0.3)
        else:
            ax.legend(handles=handles, loc="upper left", frameon=False, handlelength=1.6, borderaxespad=0.3)
    for ax in axes[len(panels):]:
        ax.set_visible(False)
    fig.tight_layout()
    os.makedirs(PATH_FIG, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(f"{PATH_FIG}/{fname}.{ext}", dpi=300)
        print(f"Saved {PATH_FIG}/{fname}.{ext}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recompute", action="store_true", help="recount outcomes from the raw files")
    parser.add_argument("--N", nargs="+", default=["1024", "2048", "4096", "8192", "16384", "32768"])
    parser.add_argument("--zoom", nargs="*", default=["2048", "4096"], help="sizes shown again in an enlarged window")
    parser.add_argument("--nmin", type=int, default=100, help="minimum number of graphs per point")
    parser.add_argument("--name", default="Phase_diagram_RRG_c3_T0_Langevin_fluctuations")
    args = parser.parse_args()
    if args.recompute or not all(os.path.exists(outcomes_file(N)) for N in args.N):
        compute_outcomes(args.N)
    plot([int(N) for N in args.N], args.nmin, args.name, zoom_N=[int(N) for N in args.zoom])


if __name__ == "__main__":
    main()
