#!/usr/bin/env python3
"""Figures of the fully connected runs from the pre-processed tables (prep_FC_counts.py, prep_FC_distances.py).

    1  fig_FC_nfixed_eps_1p000_N_<N>        <n_fixed/n_conv> vs sigma, IBMF and ODE, one curve per n_init (as Fig. 1a)
    1b fig_FC_nonconv_eps_1p000             fraction of runs that do not converge vs sigma, IBMF and ODE, one curve per N
                                            dotted line: unbounded-growth sigma_UG of Bunin (2017) (bunin_unbounded_growth.py)
    2  fig_FC_fluct_eps_0p000               <n_fluct/n_init> vs sigma, IBMF and ODE, one curve per N
    3  fig_FC_nfixed_N_eps_1p000_ninit_<n>  <n_fixed/n_conv> vs sigma, IBMF and ODE, one curve per N (n_init = 512, 1024)
    5  fig_FC_dmean_mbar_eps_1p000          mean distance between distinct fixed points / mean abundance vs sigma, IBMF and
                                            ODE, one curve per N (needs bifurcation_eps_1.000_N_<N>.csv.gz in --analysis)
    6  fig_FC_frozen_eps_1p000              fraction of sites extinct in all the fixed points found, IBMF and ODE
    6b fig_FC_frozen_ninit_ode_eps_1p000_N_<N>  same vs n_init, ODE, one curve per sigma (N = 512, 1024)
Averages are over graphs; error bars: standard error over graphs. Only graphs with all the runs of a checkpoint
(n_init) are used at that checkpoint.
Usage: python plot_FC.py --prep <folder with the tables> --out <folder for the figures> [--N1 512]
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from bunin_unbounded_growth import sigma_ug  # noqa: E402
from panel_utils import PANEL_SIZE, AXES_RECT, CBAR_WIDTH  # noqa: E402

NINIT = (128, 256, 512, 1024)
NS = (128, 256, 512, 1024)
NS_FLUCT = (256, 512, 1024)  # fig. 2: sizes shown (colours as in the other figures)
MARKERS = ['o', 's', '^', 'D', 'v', 'P', 'X', '*']
MIN_GRAPHS = 10          # minimum number of graphs of an average shown in the figures
SIGMA_MAX_NINIT = {512: 1.15, 1024: 1.15}  # fig. 3: largest sigma shown for all N, by n_init
MU = 4.0                 # mean coupling of the runs
SIGMA_MAX1 = {1024: 1.15}  # fig. 1: largest sigma shown (default 1.20), where the ODE runs of all the graphs are finished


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


def graph_average(df, col_num, col_den, min_graphs=MIN_GRAPHS):
    """mean and standard error over graphs of col_num/col_den, by (method, eps, N, sigma, n_init)"""
    d = df[df[col_den] > 0].assign(x=lambda t: t[col_num] / t[col_den])
    g = d.groupby(['method', 'eps', 'N', 'sigma', 'n_init']).x
    out = pd.DataFrame(dict(mean=g.mean(), sem=g.sem(), ng=g.size())).reset_index()
    return out[out.ng >= min_graphs]          # points with fewer graphs (runs not finished) are not shown



def fig1(C, N, out):
    """<n_fixed/n_conv> vs sigma, eps = 1, one N; IBMF filled, ODE open; one colour per n_init. Only sigma <= SIGMA_MAX1:
    above it most runs diverge (fig_FC_nonconv), and n_fixed/n_conv is a ratio of small numbers"""
    A = graph_average(C[(C.eps == 1) & (C.N == N) & (C.sigma <= SIGMA_MAX1.get(N, 1.20) + 1e-9)], 'n_fixed', 'n_conv')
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
    ax.legend(handles=h2, loc='center left', fontsize=9, frameon=False)
    ax.set_xlabel(r"$\sigma$", fontsize=16); ax.set_ylabel(r"$n_{\rm fixed}/n_{\rm conv}$", fontsize=16)
    ax.set_title(rf"fully connected, $\gamma=1$, $N={N}$", fontsize=13)
    fmt(ax)
    fig.savefig(f"{out}/fig_FC_nfixed_eps_1p000_N_{N}.pdf"); plt.close(fig)


def fig1_nonconv(C, out):
    """fraction of runs that do not converge, 1 - n_conv/n_runs, vs sigma, eps = 1; one colour per N, IBMF filled and
    ODE open. All the finished runs of each graph are used (the fraction does not depend on n_init). Averages over
    fewer than MIN_GRAPHS graphs (runs not finished) are drawn faded,"""
    D = C[C.eps == 1]
    if D.empty:
        return
    D = D[D.n_init == D.groupby(['method', 'N', 'sigma', 'graph']).n_init.transform('max')]
    D = D.assign(n_nc=D.n_runs - D.n_conv, n_init=0)     # one group per (method, N, sigma), whatever n_init per graph
    A = graph_average(D, 'n_nc', 'n_runs', min_graphs=1)
    fig, ax, _ = panel()
    fade = 0.6
    for k, N in enumerate(NS):
        for m, mk, ls, mfc in (('ibmf', 'o', '-', None), ('ode', 's', '--', 'none')):
            q = A[(A.method == m) & (A.N == N)].sort_values('sigma')
            full, few = q[q.ng >= MIN_GRAPHS], q[q.ng < MIN_GRAPHS]
            kw = dict(marker=mk, mfc=mfc, color=f"C{k}", ms=5, lw=1.3, capsize=2)
            if len(full):
                ax.errorbar(full.sigma, full['mean'], yerr=full['sem'], ls=ls, **kw)
            if len(few):
                link = pd.concat([full.tail(1), few]) if len(full) else few
                ax.plot(link.sigma, link['mean'], ls=ls, color=f"C{k}", lw=1.3, alpha=fade)
                ax.errorbar(few.sigma, few['mean'], yerr=few['sem'], ls='none', alpha=fade, **kw)
    h1 = [Line2D([], [], color=f"C{k}", lw=1.4, label=f"$N={N}$") for k, N in enumerate(NS)]
    h2 = [Line2D([], [], color='k', marker='o', ls='-', ms=5, label='IBMF'),
          Line2D([], [], color='k', marker='s', mfc='none', ls='--', ms=5, label='ODE')]
    ax.add_artist(ax.legend(handles=h1, loc='upper left', fontsize=9, frameon=False))
    ax.legend(handles=h2, loc='center left', fontsize=9, frameon=False)
    s_ug = sigma_ug(1.0, MU)                             # Bunin (2017), replica symmetric, approximate for sigma > sigma_c
    ax.axvline(s_ug, color='gray', ls=':', lw=1.2)
    ax.text(s_ug - 0.005, 0.5, r"$\sigma_{\rm UG}$", rotation=90, ha='right', va='center', fontsize=10, color='gray')
    ax.set_ylim(-0.03, 1.05); ax.set_xlim(0.97, 1.32)
    ax.set_xlabel(r"$\sigma$", fontsize=16)
    ax.set_ylabel(r"$1-n_{\rm conv}/n_{\rm init}$", fontsize=16)
    ax.set_title(r"fully connected, $\gamma=1$", fontsize=13)
    fmt(ax)
    fig.savefig(f"{out}/fig_FC_nonconv_eps_1p000.pdf"); plt.close(fig)


def fig2(C, out):
    """<n_fluct/n_init> vs sigma, eps = 0, largest checkpoint of each graph; one colour per N"""
    D = C[C.eps == 0]
    if D.empty:
        return
    D = D[D.n_init == D.groupby(['method', 'N', 'sigma', 'graph']).n_init.transform('max')]
    A = graph_average(D, 'n_fluct', 'n_runs')
    fig, ax, _ = panel()
    for k, N in [(k, N) for k, N in enumerate(NS) if N in NS_FLUCT]:
        for m, mk, ls, mfc in (('ibmf', 'o', '-', None), ('ode', 's', '--', 'none')):
            q = A[(A.method == m) & (A.N == N)].sort_values('sigma')
            if len(q):
                ax.errorbar(q.sigma, q['mean'], yerr=q['sem'], marker=mk, ls=ls, mfc=mfc, color=f"C{k}", ms=5, lw=1.3,
                            capsize=2)
    ax.axvline(np.sqrt(2), color='gray', ls=':', lw=1)
    h1 = [Line2D([], [], color=f"C{k}", lw=1.4, label=f"$N={N}$") for k, N in enumerate(NS) if N in NS_FLUCT]
    h2 = [Line2D([], [], color='k', marker='o', ls='-', ms=5, label='IBMF'),
          Line2D([], [], color='k', marker='s', mfc='none', ls='--', ms=5, label='ODE')]
    ax.add_artist(ax.legend(handles=h1, loc='upper center', fontsize=8.5, frameon=False, ncol=4, handlelength=1.3,
                            columnspacing=0.8, handletextpad=0.4, borderaxespad=0.2))   # one row above the curves
    ax.legend(handles=h2, loc='lower right', fontsize=9, frameon=False)
    ax.set_ylim(-0.03, 1.16)
    ax.set_xlabel(r"$\sigma$", fontsize=16); ax.set_ylabel(r"$n_{\rm fluct}/n_{\rm init}$", fontsize=16)
    ax.set_title(r"fully connected, $\gamma=0$", fontsize=13)
    fmt(ax)
    fig.savefig(f"{out}/fig_FC_fluct_eps_0p000.pdf"); plt.close(fig)


def fig_nfixed_N(C, ninit, out, smax=None):
    """<n_fixed/n_conv> vs sigma, eps = 1, one n_init; one colour per N, IBMF filled and ODE open. Each N stops at
    SIGMA_MAX1 (most runs diverge above it, and the ODE runs at N = 1024, sigma = 1.20 are not finished)"""
    D = C[(C.eps == 1) & (C.n_init == ninit)]
    if smax is None:
        D = D[D.sigma <= D.N.map(lambda n: SIGMA_MAX1.get(n, 1.20)) + 1e-9]
    else:                                                # same largest sigma for all N
        D = D[D.sigma <= smax + 1e-9]
    A = graph_average(D, 'n_fixed', 'n_conv')
    if A.empty:
        return
    fig, ax, _ = panel()
    for k, N in enumerate(NS):
        for m, mk, ls, mfc in (('ibmf', 'o', '-', None), ('ode', 's', '--', 'none')):
            q = A[(A.method == m) & (A.N == N)].sort_values('sigma')
            if len(q):
                ax.errorbar(q.sigma, q['mean'], yerr=q['sem'], marker=mk, ls=ls, mfc=mfc, color=f"C{k}", ms=5, lw=1.3,
                            capsize=2)
    h1 = [Line2D([], [], color=f"C{k}", lw=1.4, label=f"$N={N}$") for k, N in enumerate(NS)]
    h2 = [Line2D([], [], color='k', marker='o', ls='-', ms=5, label='IBMF'),
          Line2D([], [], color='k', marker='s', mfc='none', ls='--', ms=5, label='ODE')]
    ax.add_artist(ax.legend(handles=h1, loc='upper left', fontsize=9, frameon=False))
    ax.legend(handles=h2, loc='center left', fontsize=9, frameon=False)
    ax.set_xlabel(r"$\sigma$", fontsize=16); ax.set_ylabel(r"$n_{\rm fixed}/n_{\rm conv}$", fontsize=16)
    ax.set_title(rf"fully connected, $\gamma=1$, $n_{{\rm init}}={ninit}$", fontsize=13)
    fmt(ax)
    fig.savefig(f"{out}/fig_FC_nfixed_N_eps_1p000_ninit_{ninit}.pdf"); plt.close(fig)


def graph_mbar(folder, N):
    """mean abundance per (method, sigma, graph): mean of n_ave over the distinct fixed points, weighted by the fraction
    of runs that reached them (bifurcation_eps_1.000_N_<N>.csv.gz of prep_FC_bifurcation.py); None if not available"""
    f = f"{folder}/bifurcation_eps_1.000_N_{N}.csv.gz"
    if not os.path.exists(f):
        return None
    B = pd.read_csv(f)
    B = B.assign(x=B.n_ave * B.fraction, sigma=B.sigma.map(lambda v: f"{v:.3f}"))
    w = B.groupby(['method', 'sigma', 'seedgraph']).agg(x=('x', 'sum'), f=('fraction', 'sum'))
    return w.x / w.f


def fig_dmean(prep, out, smax=1.15, per_mbar=True, analysis=None):
    """mean distance between the fixed points reached by pairs of converged runs at distinct fixed points, vs sigma,
    eps = 1; one colour per N, IBMF filled and ODE open. Per graph: mean of d over the pairs of runs (weights c_k c_l),
    divided by the mean abundance of the graph (per_mbar; graph_mbar, only the N with those data); average and standard
    error over the graphs with at least two fixed points"""
    rows = []
    for N in NS:
        f = f"{prep}/distances_eps_1.000_N_{N}.npz"
        if not os.path.exists(f):
            continue
        mb = graph_mbar(analysis or prep, N) if per_mbar else None
        if per_mbar and mb is None:
            print(f"fig_dmean: no mean abundances for N={N}, skipped")
            continue
        Z = np.load(f)
        for key in Z.files:
            m = re.match(r"(ibmf|ode)_([0-9.]+)_g_mean$", key)
            if not m:
                continue
            gm = Z[key].astype(float)
            if per_mbar:
                gr = Z[key.replace('g_mean', 'graphs')]
                gm = gm / np.array([mb.get((m.group(1), m.group(2), int(g)), np.nan) for g in gr])
            gm = gm[np.isfinite(gm) & (Z[key.replace('g_mean', 'g_pairs')] > 0)]
            rows.append(dict(method=m.group(1), sigma=float(m.group(2)), N=N, mean=gm.mean() if len(gm) else np.nan,
                             sem=gm.std(ddof=1) / np.sqrt(len(gm)) if len(gm) > 1 else np.nan, ng=len(gm)))
    A = pd.DataFrame(rows)
    if A.empty:
        return
    A = A[(A.ng >= MIN_GRAPHS) & (A.sigma <= smax + 1e-9)]
    if A.empty:
        return
    fig, ax, _ = panel()
    for k, N in enumerate(NS):
        for m, mk, ls, mfc in (('ibmf', 'o', '-', None), ('ode', 's', '--', 'none')):
            q = A[(A.method == m) & (A.N == N)].sort_values('sigma')
            if len(q):
                ax.errorbar(q.sigma, q['mean'], yerr=q['sem'], marker=mk, ls=ls, mfc=mfc, color=f"C{k}", ms=5, lw=1.3,
                            capsize=2)
    h1 = [Line2D([], [], color=f"C{k}", lw=1.4, label=f"$N={N}$") for k, N in enumerate(NS)]
    h2 = [Line2D([], [], color='k', marker='o', ls='-', ms=5, label='IBMF'),
          Line2D([], [], color='k', marker='s', mfc='none', ls='--', ms=5, label='ODE')]
    ax.add_artist(ax.legend(handles=h1, loc='upper left', fontsize=9, frameon=False))
    ax.legend(handles=h2, loc='lower right', fontsize=9, frameon=False)
    ax.set_xlabel(r"$\sigma$", fontsize=16); ax.set_ylabel(r"$\langle d\rangle/\bar m$" if per_mbar else r"$\langle d\rangle$", fontsize=16)
    ax.set_title(r"fully connected, $\gamma=1$", fontsize=13)
    fmt(ax)
    fig.savefig(f"{out}/fig_FC_dmean{'_mbar' if per_mbar else ''}_eps_1p000.pdf"); plt.close(fig)


def fig_frozen(C, out):
    """fraction of sites extinct in all the fixed points found on the graph, eps = 1, largest checkpoint common to all
    the graphs of a (method, N, sigma); IBMF filled, ODE open; one colour per N"""
    D = C[(C.eps == 1)].dropna(subset=['frozen0'])
    if D.empty:
        return
    kmax = D.groupby(['method', 'N', 'sigma', 'graph']).n_init.transform('max')
    D = D[D.n_init == D.assign(k=kmax).groupby(['method', 'N', 'sigma']).k.transform('min')]
    g = D.groupby(['method', 'N', 'sigma'])
    A = pd.DataFrame(dict(f0=g.frozen0.mean(), f0e=g.frozen0.sem(), p0=g.p0_mean.mean(), k=g.n_init.first(),
                          ng=g.size())).reset_index()
    A = A[A.ng >= MIN_GRAPHS]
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


def fig_frozen_ninit(C, N, out, sigmas=(0.70, 0.80, 0.90, 1.00, 1.10), method='ode'):
    """fraction of sites extinct in all the fixed points found, vs n_init, eps = 1, one N; one colour per sigma. Only
    the graphs with all the checkpoints (n_init = 128 ... 1024)"""
    D = C[(C.eps == 1) & (C.N == N) & (C.method == method)].dropna(subset=['frozen0'])
    D = D[D.groupby(['sigma', 'graph']).n_init.transform('max') == max(NINIT)]
    g = D.groupby(['sigma', 'n_init']).frozen0
    A = pd.DataFrame(dict(f0=g.mean(), f0e=g.sem(), ng=g.size())).reset_index()
    A = A[A.ng >= MIN_GRAPHS]
    if A.empty:
        return
    fig, ax, _ = panel()
    for k, s in enumerate(sigmas):
        q = A[np.isclose(A.sigma, s)].sort_values('n_init')
        if len(q):
            ax.errorbar(q.n_init, q.f0, yerr=q.f0e, marker=MARKERS[k], color=f"C{k}", ms=5, lw=1.3, capsize=2,
                        label=rf"$\sigma={s:.2f}$")
    ax.set_xscale('log'); ax.set_xlim(100, 1300)
    lo, hi = ax.get_ylim(); ax.set_ylim(lo - 0.25 * (hi - lo), hi)      # room for the legend below the curves
    ax.legend(loc='lower left', fontsize=8.5, frameon=False, ncol=2, columnspacing=0.8, handlelength=1.8)
    ax.set_xlabel(r"$n_{\rm init}$", fontsize=16); ax.set_ylabel("frozen at 0", fontsize=15)
    ax.set_title(rf"fully connected, $\gamma=1$, $N={N}$, {method.upper()}", fontsize=13)
    fmt(ax)
    fig.savefig(f"{out}/fig_FC_frozen_ninit_{method}_eps_1p000_N_{N}.pdf"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prep', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--analysis', default=None, help='folder with bifurcation_*.csv.gz (default: --prep)')
    ap.add_argument('--N1', type=int, default=512)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    set_style()
    C = load_counts(a.prep)
    if not C.empty:
        print(C.groupby(['eps', 'method', 'N']).agg(sigmas=('sigma', 'nunique'), graphs=('graph', 'nunique'),
                                                  max_ninit=('n_init', 'max')).to_string())
        fig1(C, a.N1, a.out)
        fig1_nonconv(C, a.out)
        fig2(C, a.out)
        for n in (512, 1024):
            fig_nfixed_N(C, n, a.out, smax=SIGMA_MAX_NINIT.get(n))
        fig_frozen(C, a.out)
        for n in (512, 1024):
            fig_frozen_ninit(C, n, a.out)
    fig_dmean(a.prep, a.out, analysis=a.analysis)
    print("figures:", sorted(os.listdir(a.out)))


if __name__ == '__main__':
    main()
