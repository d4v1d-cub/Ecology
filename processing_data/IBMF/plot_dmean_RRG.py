#!/usr/bin/env python3
"""Mean distance between distinct fixed points vs mu, RRG c = 3, one sigma (default 0.15), one curve per N; same
definition and style as fig_FC_dmean_eps_1p000 (fc/plot_FC.py), for comparison with the fully connected model.

Per graph (files *_analysis.npz of analyse_IBMF_fixedpoints_bin.py, n_init = 2048): mean of d over the ordered pairs of
converged runs that reached distinct fixed points, sum_d / (P - sum_k w_k (w_k - 1)), with P = W (W - 1) all the ordered
pairs of distinct runs (pairs at the same fixed point have d = 0 and are excluded, as for the fully connected runs).
Average and standard error over the graphs with at least two fixed points.
d is divided by the mean abundance mbar at the same mu: mean over the fixed points (weighted by the fraction of runs) and
over the graphs of the bifurcation runs (--bif, N = 1024, three graphs, n_init = 2048, mu = 0.33 ... 0.43). The
per-analysis files do not contain mbar; it differs between graphs by < 1% and between N = 1024 and 16384 by < 0.4%
(checked at mu = 0.33, 0.35).
Usage: python plot_dmean_RRG.py --analysis <.../CountFP_fixedpoints_analysis/analysis> --bif <bifurcation_runs_sigma_0.150.csv.gz>
                                --out <folder> [--sigma 0.150]
"""
import argparse
import glob
import os
import re
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "fc"))
from plot_FC import panel, fmt, set_style, MIN_GRAPHS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--analysis', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--sigma', default="0.150")
    ap.add_argument('--bif', required=True)
    ap.add_argument('--N_bif', type=int, default=1024)
    a = ap.parse_args()
    rows = []
    for f in glob.glob(f"{a.analysis}/sigma_{a.sigma}/mu_*/*_analysis.npz"):
        Z = np.load(f)
        w = Z['counts'].astype(float)
        p_diff = float(Z['P']) - (w * (w - 1)).sum()          # ordered pairs of runs at distinct fixed points
        if p_diff <= 0:
            continue
        rows.append(dict(mu=float(Z['mu']), N=int(Z['N']), g=int(Z['seed_graph']), d=float(Z['sum_d']) / p_diff))
    D = pd.DataFrame(rows)
    B = pd.read_csv(a.bif)
    B = B[(B.N == a.N_bif) & (B.ninitcond == B.ninitcond.max())].assign(mu=lambda t: t.mu.round(4))
    w = B.assign(x=B.n_ave * B.fraction).groupby(['seedgraph', 'mu']).agg(x=('x', 'sum'), f=('fraction', 'sum'))
    mbar = (w.x / w.f).groupby('mu').mean()             # mean abundance vs mu, averaged over the graphs
    D = D.assign(d=D.d / D.mu.round(4).map(mbar)).dropna()
    g = D.groupby(['N', 'mu']).d
    A = pd.DataFrame(dict(mean=g.mean(), sem=g.sem(), ng=g.size())).reset_index()
    print(A.to_string())
    A = A[A.ng >= MIN_GRAPHS]
    set_style()
    fig, ax, _ = panel()
    Ns = sorted(A.N.unique())
    for k, N in enumerate(Ns):
        q = A[A.N == N].sort_values('mu')
        ax.errorbar(q.mu, q['mean'], yerr=q['sem'], marker='o', ls='-', color=f"C{k}", ms=5, lw=1.3, capsize=2)
    h = [Line2D([], [], color=f"C{k}", lw=1.4, label=f"$N={N}$") for k, N in enumerate(Ns)]
    ax.legend(handles=h, loc='best', fontsize=9, frameon=False)
    ax.set_xlabel(r"$\mu$", fontsize=16); ax.set_ylabel(r"$\langle d\rangle/\bar m$", fontsize=16)
    ax.set_title(rf"RRG $c=3$, $\sigma={float(a.sigma):.2f}$, IBMF", fontsize=13)
    fmt(ax)
    s = a.sigma.replace('.', 'p')
    fig.savefig(f"{a.out}/fig_RRG_dmean_mbar_sigma_{s}.pdf"); plt.close(fig)


if __name__ == '__main__':
    main()
