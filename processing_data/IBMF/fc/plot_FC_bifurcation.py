#!/usr/bin/env python3
"""Bifurcation diagrams vs sigma of one fully connected graph, from prep_FC_bifurcation.py.

One figure per method (IBMF, ODE) and quantity: for each sigma, one point per distinct fixed point, coloured by the
fraction phi of the runs that reached it (viridis, log scale, as the bifurcation diagrams of the sparse graphs).
Quantities: n0 (m_0), n_ext ((N_e^i - <N_e>)/N, centred over the distinct fixed points at each sigma), d_ref, h_ref/N,
mbar (mean abundance) and n_ave (mean abundance minus its mean over the distinct fixed points at each sigma).
Vertical dotted lines: sigma_c = sqrt(2)/(1 + gamma) and sigma_UG of Bunin (2017), if inside the range shown.
Only sigma <= --smax (default 1.15).
Usage: python plot_FC_bifurcation.py --data bifurcation_eps_1.000_N_512.csv.gz --graph 1 --out <folder>
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bunin_unbounded_growth import sigma_c, sigma_ug  # noqa: E402

MU = 4.0
YLABELS = {'n0': r"$m_0$", 'n_ext': r"$(N_e^i-\langle N_e\rangle)/N$", 'd_ref': r"$d_{\rm ref}$",
           'h_ref': r"$h_{\rm ref}$", 'mbar': r"$\bar m$", 'n_ave': r"$\bar m^i-\langle\bar m\rangle$"}
CENTRED = {'n_ext', 'n_ave'}      # minus the mean over the distinct fixed points at the same sigma (unweighted)
COLUMN = {'mbar': 'n_ave'}        # 'mbar': the mean abundance itself, not centred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--graph', type=int, default=1)
    ap.add_argument('--out', required=True)
    ap.add_argument('--quantities', nargs='*', default=['n0', 'n_ext', 'd_ref', 'h_ref', 'mbar', 'n_ave'])
    ap.add_argument('--smax', type=float, default=1.15, help='largest sigma shown (above it most runs diverge)')
    a = ap.parse_args()
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "stix", "axes.linewidth": 1.2})
    D = pd.read_csv(a.data)
    D = D[(D.seedgraph == a.graph) & (D.sigma <= a.smax + 1e-9)]
    for method, sub in D.groupby('method'):
        eps, N, ninit = float(sub.eps.iloc[0]), int(sub.N.iloc[0]), int(sub.ninitcond.iloc[0])
        sub = sub.sort_values('fraction')                  # the most frequent fixed points on top
        for y in a.quantities:
            v = sub[COLUMN.get(y, y)].astype(float)
            if y in ('n_ext', 'h_ref'):
                v = v / N
            if y in CENTRED:
                v = v - v.groupby(sub.sigma).transform('mean')
            fig, ax = plt.subplots(figsize=(4.6, 3.4))
            fig.subplots_adjust(left=0.2, bottom=0.17, right=0.95, top=0.9)
            sc = ax.scatter(sub.sigma, v, c=sub.fraction, cmap='viridis', norm=LogNorm(1.0 / ninit, 1.0), s=12, lw=0)
            for s in (sigma_c(eps), sigma_ug(eps, MU)):
                if s <= a.smax + 0.02:
                    ax.axvline(s, color='gray', ls=':', lw=1)
            ax.set_xlim(sub.sigma.min() - 0.02, sub.sigma.max() + 0.02)
            ax.set_xlabel(r"$\sigma$", fontsize=15); ax.set_ylabel(YLABELS[y], fontsize=15)
            ax.set_title(rf"FC, $\gamma={eps:g}$, $N={N}$, graph {a.graph}, {method.upper()}", fontsize=11)
            ax.tick_params(which='both', direction='in', top=True, right=True, labelsize=11)
            cb = fig.colorbar(sc, ax=ax); cb.set_label(r"$\phi$", fontsize=14)
            eps_s = f"{eps:.3f}".replace('.', 'p')
            fig.savefig(f"{a.out}/fig_FC_bif_eps_{eps_s}_N_{N}_graph_{a.graph}_{method}_{y}.pdf")
            plt.close(fig)
    print("figures in", a.out)


if __name__ == '__main__':
    main()
