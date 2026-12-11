#!/usr/bin/env python3
"""Figures of the fully connected runs from the pre-processed tables (prep_FC_counts.py, prep_FC_distances.py).

    1  fig_FC_nfixed_eps_1p000_N_<N>        <n_fixed/n_conv> vs sigma, IBMF and ODE, one curve per n_init (as Fig. 1a)
    2  fig_FC_fluct_eps_0p000               <n_fluct/n_init> vs sigma, IBMF and ODE, one curve per N
    3  fig_FC_nfixed_ninit_ibmf_eps_1p000   n_fixed/n_conv vs sigma, all n_init (colour bar) and N (line style), IBMF,
                                            inset: centroid of the region spanned by the n_init curves vs N (as Fig. 5a)
    4  fig_FC_nfixed_ninit_ode_eps_1p000    same, integration of the dynamics
    5  fig_FC_Pd_eps_1p000_sigma_<s>_<m>    P(d) between fixed points, one curve per N, IBMF (ibmf) and ODE (ode)
    6  fig_FC_frozen_eps_1p000              fraction of sites extinct in all the fixed points found, IBMF and ODE
Averages are over graphs; error bars: standard error over graphs. Only graphs with all the runs of a checkpoint
(n_init) are used at that checkpoint.
Usage: python plot_FC.py --prep <folder with the tables> --out <folder for the figures> [--N1 512] [--sigma_d 1.000]
"""
import argparse
import glob
import os
import re
import sys

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.cm import ScalarMappable

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from panel_utils import PANEL_SIZE, AXES_RECT, CBAR_WIDTH, nodot  # noqa: E402

NINIT = (128, 256, 512, 1024)
NS = (128, 256, 512, 1024)
MARKERS = ['o', 's', '^', 'D', 'v', 'P', 'X', '*']


def set_style():
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "stix", "axes.linewidth": 1.2})


def fmt(ax, ts=12):
    for which, L in (("minor", 3), ("major", 5)):
        ax.tick_params(axis='both', which=which, direction='in', top=True, right=True, labelsize=ts, length=L)


def panel(cbar=False):
    W, H = PANEL_SIZE
    _, b, _, h = AXES_RECT
    if cbar:
        l, gap, room = 0.78, 0.10, 0.52
        w = W - l - gap - CBAR_WIDTH - room
    else:
        l, w = AXES_RECT[0], AXES_RECT[2]
    fig = plt.figure(figsize=PANEL_SIZE)
    ax = fig.add_axes([l / W, b / H, w / W, h / H])
    cax = fig.add_axes([(l + w + 0.10) / W, b / H, CBAR_WIDTH / W, h / H]) if cbar else None
    return fig, ax, cax


def load_counts(prep):
    frames = []
    for f in glob.glob(f"{prep}/counts_eps_*_N_*.csv"):
        eps, N = re.search(r"counts_eps_([0-9.]+)_N_(\d+)", f).groups()
        df = pd.read_csv(f, comment='#')
        if len(df):
            frames.append(df.assign(eps=float(eps), N=int(N)))
    return pd.concat(frames) if frames else pd.DataFrame()


def graph_average(df, col_num, col_den):
    """mean and standard error over graphs of col_num/col_den, by (method, eps, N, sigma, n_init)"""
    d = df[df[col_den] > 0].assign(x=lambda t: t[col_num] / t[col_den])
    g = d.groupby(['method', 'eps', 'N', 'sigma', 'n_init']).x
    return pd.DataFrame(dict(mean=g.mean(), sem=g.sem(), ng=g.size())).reset_index()


def ninit_colors():
    cmap = plt.get_cmap("viridis")
    return {n: cmap(0.92 * k / (len(NINIT) - 1)) for k, n in enumerate(NINIT)}


def fig1(C, N, out):
    """<n_fixed/n_conv> vs sigma, eps = 1, one N; IBMF filled, ODE open; one colour per n_init"""
    A = graph_average(C[(C.eps == 1) & (C.N == N)], 'n_fixed', 'n_conv')
    if A.empty:
        return
    cols = {128: 'C9', 256: 'C0', 512: 'C1', 1024: 'C2'}
    fig, ax, _ = panel()
    for n in NINIT:
        for m, mk, ls, mfc in (('ibmf', 'o', '-', None), ('ode', 's', '--', 'none')):
            q = A[(A.method == m) & (A.n_init == n)].sort_values('sigma')
            if len(q):
                ax.errorbar(q.sigma, q['mean'], yerr=q['sem'], marker=mk, ls=ls, mfc=mfc, color=cols[n], ms=5, lw=1.3,
                            capsize=2)
    h1 = [Line2D([], [], color=cols[n], lw=1.4, label=rf"$n_{{\rm init}}={n}$") for n in NINIT]
    h2 = [Line2D([], [], color='k', marker='o', ls='-', ms=5, label='IBMF'),
          Line2D([], [], color='k', marker='s', mfc='none', ls='--', ms=5, label='ODE')]
    ax.add_artist(ax.legend(handles=h1, loc='upper left', fontsize=9, frameon=False))
    ax.legend(handles=h2, loc='lower right', fontsize=9, frameon=False)
    ax.set_xlabel(r"$\sigma$", fontsize=16); ax.set_ylabel(r"$n_{\rm fixed}/n_{\rm conv}$", fontsize=16)
    ax.set_title(rf"fully connected, $\gamma=1$, $N={N}$", fontsize=13)
    fmt(ax)
    fig.savefig(f"{out}/fig_FC_nfixed_eps_1p000_N_{N}.pdf"); plt.close(fig)


def fig2(C, out):
    """<n_fluct/n_init> vs sigma, eps = 0, largest checkpoint of each graph; one colour per N"""
    D = C[C.eps == 0]
    if D.empty:
        return
    D = D[D.n_init == D.groupby(['method', 'N', 'sigma', 'graph']).n_init.transform('max')]
    A = graph_average(D, 'n_fluct', 'n_runs')
    fig, ax, _ = panel()
    for k, N in enumerate(NS):
        for m, mk, ls, mfc in (('ibmf', 'o', '-', None), ('ode', 's', '--', 'none')):
            q = A[(A.method == m) & (A.N == N)].sort_values('sigma')
            if len(q):
                ax.errorbar(q.sigma, q['mean'], yerr=q['sem'], marker=mk, ls=ls, mfc=mfc, color=f"C{k}", ms=5, lw=1.3,
                            capsize=2)
    ax.axvline(np.sqrt(2), color='gray', ls=':', lw=1)
    h1 = [Line2D([], [], color=f"C{k}", lw=1.4, label=f"$N={N}$") for k, N in enumerate(NS)]
    h2 = [Line2D([], [], color='k', marker='o', ls='-', ms=5, label='IBMF'),
          Line2D([], [], color='k', marker='s', mfc='none', ls='--', ms=5, label='ODE')]
    ax.add_artist(ax.legend(handles=h1, loc='center left', fontsize=9, frameon=False))
    ax.legend(handles=h2, loc='lower right', fontsize=9, frameon=False)
    ax.set_ylim(-0.03, 1.05)
    ax.set_xlabel(r"$\sigma$", fontsize=16); ax.set_ylabel(r"$n_{\rm fluct}/n_{\rm init}$", fontsize=16)
    ax.set_title(r"fully connected, $\gamma=0$", fontsize=13)
    fmt(ax)
    fig.savefig(f"{out}/fig_FC_fluct_eps_0p000.pdf"); plt.close(fig)


def centroid_extremes(mu, w, thr=0.05):
    """centroid of the piecewise-linear width w(mu) and first/last mu with w = thr (as in Fig. 5 of the manuscript)"""
    num = sum((mu[i + 1] - mu[i]) * (w[i] * (2 * mu[i] + mu[i + 1]) + w[i + 1] * (mu[i] + 2 * mu[i + 1])) / 6
              for i in range(len(mu) - 1))
    den = np.trapezoid(w, mu)
    if den <= 0:
        return np.nan, np.nan, np.nan, True
    above = w > thr
    if not above.any():
        return num / den, np.nan, np.nan, True
    i0, i1 = np.argmax(above), len(w) - 1 - np.argmax(above[::-1])
    op = i0 == 0 or i1 == len(w) - 1
    left = mu[0] if i0 == 0 else mu[i0 - 1] + (thr - w[i0 - 1]) * (mu[i0] - mu[i0 - 1]) / (w[i0] - w[i0 - 1])
    right = mu[-1] if i1 == len(w) - 1 else mu[i1] + (thr - w[i1]) * (mu[i1 + 1] - mu[i1]) / (w[i1 + 1] - w[i1])
    return num / den, left, right, op


def fig5a(C, method, out):
    """n_fixed/n_conv vs sigma for all n_init (colour bar) and N (line style), eps = 1, with the centroid inset"""
    A = graph_average(C[(C.eps == 1) & (C.method == method)], 'n_fixed', 'n_conv')
    if A.empty:
        return
    set_style()
    cols = ninit_colors()
    styles = {128: (':', '^', 'white'), 256: ('-.', 'v', 'white'), 512: ('--', 's', 'white'), 1024: ('-', 'o', None)}
    fig, ax, cax = panel(cbar=True)
    for N in NS:
        ls, mk, mfc = styles[N]
        for n in NINIT:
            q = A[(A.N == N) & (A.n_init == n)].sort_values('sigma')
            if len(q):
                ax.plot(q.sigma, q['mean'], ls=ls, marker=mk, mfc=mfc or cols[n], color=cols[n], ms=4, lw=1.2)
                ax.errorbar(q.sigma, q['mean'], yerr=q['sem'], fmt='none', ecolor=cols[n], elinewidth=0.9, capsize=1.2)
    ax.set_ylim(-0.02, 1.05)
    ax.set_xlabel(r"$\sigma$", fontsize=16); ax.set_ylabel(r"$n_{\rm fixed}/n_{\rm conv}$", fontsize=16)
    ax.set_title(rf"FC, $\gamma=1$, {'IBMF' if method == 'ibmf' else 'ODE'}", fontsize=13)
    fmt(ax)
    norm = BoundaryNorm(np.arange(len(NINIT) + 1) - 0.5, len(NINIT))
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap=ListedColormap([cols[n] for n in NINIT])), cax=cax,
                      ticks=np.arange(len(NINIT)))
    cb.ax.set_yticklabels([str(n) for n in NINIT]); cb.ax.tick_params(labelsize=9, length=0)
    cb.ax.set_title(r"$n_{\rm init}$", fontsize=11, pad=4)
    h = [Line2D([], [], color='0.3', ls=styles[N][0], marker=styles[N][1], ms=4, mfc=styles[N][2] or '0.3', lw=1.2,
                label=f"$N={N}$") for N in NS]
    ax.legend(handles=h, loc='upper left', fontsize=8.5, frameon=False, handlelength=2.2, labelspacing=0.15)
    # inset: centroid of the region spanned by the curves with the smallest and the largest n_init present at each N
    W, H = PANEL_SIZE
    pos = ax.get_position()
    ins = fig.add_axes([pos.x1 - 1.2 / W, pos.y0 + 0.42 / H, 1.05 / W, 0.72 / H])
    ins.patch.set_alpha(0)
    for N in NS:
        q = A[A.N == N]
        ks = sorted(q.n_init.unique())
        if len(ks) < 2:
            continue
        lo = q[q.n_init == ks[-1]].set_index('sigma')['mean']
        up = q[q.n_init == ks[0]].set_index('sigma')['mean']
        s = np.array(sorted(set(lo.index) & set(up.index)))
        if len(s) < 2:
            continue
        cen, left, right, op = centroid_extremes(s, np.clip(up.loc[s].values - lo.loc[s].values, 0, None))
        if np.isfinite(cen) and np.isfinite(left):
            ins.errorbar(N, cen, yerr=[[cen - left], [right - cen]], fmt='o', ms=4, color='0.2',
                         mfc='white' if op else '0.2', mew=1.0, elinewidth=1.0, capsize=2)
    ins.set_xscale('log'); ins.set_xlabel(r"$N$", fontsize=10, labelpad=0); ins.set_ylabel(r"$\sigma$", fontsize=10)
    fmt(ins, ts=8.5)
    fig.savefig(f"{out}/fig_FC_nfixed_ninit_{method}_eps_1p000.pdf"); plt.close(fig)


def fig_Pd(prep, sigma, out):
    """P(d) for eps = 1 at one sigma, one curve per N, IBMF and ODE in separate figures"""
    for method in ('ibmf', 'ode'):
        fig, ax, _ = panel()
        found = False
        for k, N in enumerate(NS):
            f = f"{prep}/distances_eps_1.000_N_{N}.npz"
            if not os.path.exists(f):
                continue
            Z = np.load(f)
            key = f"{method}_{float(sigma):.3f}_"
            if key + 'hist' not in Z:
                continue
            e, h = Z[key + 'edges'], Z[key + 'hist']
            if h.sum() == 0:
                continue
            p = h / (h.sum() * np.diff(e))
            ax.stairs(np.where(p > 0, p, np.nan), e, color=f"C{k}", lw=1.4,
                      label=f"$N={N}$ ({len(Z[key + 'graphs'])} graphs)")
            found = True
        if not found:
            plt.close(fig)
            continue
        ax.set_yscale('log')
        ax.set_xlabel(r"$d$", fontsize=16); ax.set_ylabel(r"$P(d)$", fontsize=16)
        ax.set_title(rf"FC, $\gamma=1$, $\sigma={float(sigma):.2f}$, {'IBMF' if method == 'ibmf' else 'ODE'}",
                     fontsize=13)
        ax.legend(loc='upper left', fontsize=9, frameon=False)
        fmt(ax)
        fig.savefig(f"{out}/fig_FC_Pd_eps_1p000_sigma_{nodot(f'{float(sigma):.3f}')}_{method}.pdf"); plt.close(fig)


def fig_frozen(C, out):
    """fraction of sites extinct in all the fixed points found on the graph, eps = 1, largest checkpoint common to all
    the graphs of a (method, N, sigma); IBMF filled, ODE open; one colour per N"""
    D = C[(C.eps == 1)].dropna(subset=['frozen0'])
    if D.empty:
        return
    kmax = D.groupby(['method', 'N', 'sigma', 'graph']).n_init.transform('max')
    D = D[D.n_init == D.assign(k=kmax).groupby(['method', 'N', 'sigma']).k.transform('min')]
    g = D.groupby(['method', 'N', 'sigma'])
    A = pd.DataFrame(dict(f0=g.frozen0.mean(), f0e=g.frozen0.sem(), p0=g.p0_mean.mean(), k=g.n_init.first())).reset_index()
    fig, ax, _ = panel()
    for k, N in enumerate(NS):
        for m, mk, ls, mfc in (('ibmf', 'o', '-', None), ('ode', 's', '--', 'none')):
            q = A[(A.method == m) & (A.N == N)].sort_values('sigma')
            if len(q):
                ax.errorbar(q.sigma, q.f0, yerr=q.f0e, marker=mk, ls=ls, mfc=mfc, color=f"C{k}", ms=5, lw=1.3, capsize=2)
                if m == 'ibmf':
                    ax.plot(q.sigma, q.p0, ls=':', color=f"C{k}", lw=1.0)
    h1 = [Line2D([], [], color=f"C{k}", lw=1.4, label=f"$N={N}$") for k, N in enumerate(NS)]
    h2 = [Line2D([], [], color='k', marker='o', ls='-', ms=5, label='frozen at 0, IBMF'),
          Line2D([], [], color='k', marker='s', mfc='none', ls='--', ms=5, label='frozen at 0, ODE'),
          Line2D([], [], color='k', ls=':', lw=1.0, label=r'$p_0$ (IBMF)')]
    ax.add_artist(ax.legend(handles=h1, loc='upper left', fontsize=9, frameon=False))
    ax.legend(handles=h2, loc='lower left', fontsize=8.5, frameon=False)
    ax.set_xlabel(r"$\sigma$", fontsize=16); ax.set_ylabel("fraction of sites", fontsize=15)
    ax.set_title(r"fully connected, $\gamma=1$", fontsize=13)
    fmt(ax)
    fig.savefig(f"{out}/fig_FC_frozen_eps_1p000.pdf"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prep', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--N1', type=int, default=512)
    ap.add_argument('--sigma_d', default="1.000")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    set_style()
    C = load_counts(a.prep)
    if not C.empty:
        print(C.groupby(['eps', 'method', 'N']).agg(sigmas=('sigma', 'nunique'), graphs=('graph', 'nunique'),
                                                  max_ninit=('n_init', 'max')).to_string())
        fig1(C, a.N1, a.out)
        fig2(C, a.out)
        for m in ('ibmf', 'ode'):
            fig5a(C, m, a.out)
        fig_frozen(C, a.out)
    fig_Pd(a.prep, a.sigma_d, a.out)
    print("figures:", sorted(os.listdir(a.out)))


if __name__ == '__main__':
    main()
