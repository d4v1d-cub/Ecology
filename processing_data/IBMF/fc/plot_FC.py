#!/usr/bin/env python3
"""Figures of the fully connected runs from the pre-processed tables (prep_FC_counts.py, prep_FC_distances.py).

    1  fig_FC_nfixed_eps_1p000_N_<N>        <n_fixed/n_conv> vs sigma, IBMF and ODE, one curve per n_init (as Fig. 1a)
    1b fig_FC_unbounded_eps_1p000           fraction of runs with unbounded growth vs sigma, IBMF and ODE, one curve per N
                                            dotted line: unbounded-growth sigma_UG of Bunin (2017) (bunin_unbounded_growth.py)
    2  fig_FC_fluct_eps_0p000               <n_fluct/n_init> vs sigma, IBMF and ODE, one curve per N
    3  fig_FC_nfixed_N_eps_1p000_ninit_<n>  <n_fixed/n_conv> vs sigma, IBMF and ODE, one curve per N (n_init = 512, 1024)
    5  fig_FC_dmean_mbar_eps_1p000          mean distance between distinct fixed points / mean abundance vs sigma, IBMF and
                                            ODE, one curve per N (needs bifurcation_eps_1.000_N_<N>.csv.gz in --analysis)
    6  fig_FC_frozen_eps_1p000              fraction of sites extinct in all the fixed points found, IBMF and ODE
    6b fig_FC_frozen_ninit[_<m>]_eps_1p000_N_512  frozen sites vs n_init, one curve per sigma (both methods, or one)
    6c fig_FC_frozen_nfixed[_<m>]_eps_1p000_N_512  frozen sites vs number of distinct fixed points, one curve per sigma
                                            (needs --fixedpoints, the npz file of prep_FC_export_fixedpoints.py)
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
N_GRAPHS = 20            # graphs of each (N, sigma)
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
    above it most runs diverge (fig_FC_unbounded), and n_fixed/n_conv is a ratio of small numbers"""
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


def fig_unbounded(C, out):
    """fraction of runs with unbounded growth (an abundance above the threshold of the program), n_div/n_runs, vs sigma,
    eps = 1; one colour per N, IBMF filled and ODE open. All the finished runs of each graph up to n_init = 1024 are used
    (the fraction does not depend on n_init). Averages over fewer than N_GRAPHS graphs (ODE runs not finished) are drawn
    faded: they are biased, because the runs that diverge are much faster and their graphs finished first"""
    D = C[(C.eps == 1) & (C.n_init <= max(NINIT))]
    if D.empty:
        return
    D = D[D.n_init == D.groupby(['method', 'N', 'sigma', 'graph']).n_init.transform('max')]
    D = D.assign(n_init=0)     # one group per (method, N, sigma), whatever n_init per graph
    A = graph_average(D, 'n_div', 'n_runs', min_graphs=1)
    fig, ax, _ = panel()
    fade = 0.6
    for k, N in enumerate(NS):
        for m, mk, ls, mfc in (('ibmf', 'o', '-', None), ('ode', 's', '--', 'none')):
            q = A[(A.method == m) & (A.N == N)].sort_values('sigma')
            full, few = q[q.ng >= N_GRAPHS], q[q.ng < N_GRAPHS]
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
    ax.set_ylabel(r"$n_{\rm UG}/n_{\rm init}$", fontsize=16)
    ax.set_title(r"fully connected, $\gamma=1$", fontsize=13)
    fmt(ax)
    fig.savefig(f"{out}/fig_FC_unbounded_eps_1p000.pdf"); plt.close(fig)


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
    D = C[(C.eps == 1) & (C.n_init <= max(NINIT))].dropna(subset=['frozen0'])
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


def fig_frozen_ninit(C, N, out, methods=('ibmf', 'ode'), sigmas=(0.80, 0.90, 1.00, 1.10)):
    """analogue of the manuscript figure of the sparse graphs (figure_frozen_ms in process_IBMF_count_fixedpoints.ipynb).
    Main panel: fraction of sites frozen (extinct in all the fixed points found) among the first k runs of a graph, vs k,
    eps = 1, one N; one colour per sigma, IBMF filled and ODE open. Only the k reached by all the graphs at every sigma.
    Inset: fraction frozen among all these runs (m = 0) and mean fraction p0 of extinct species in a fixed point, vs
    sigma, with the colours of the main panel (no site is frozen at 1; p0 is the same for IBMF and ODE within 0.001)"""
    D = C[(C.eps == 1) & (C.N == N) & C.sigma.round(3).isin(np.round(sigmas, 3))].dropna(subset=['frozen0'])
    g = D.groupby(['method', 'sigma', 'n_init'])
    A = pd.DataFrame(dict(f0=g.frozen0.mean(), f0e=g.frozen0.sem(), p0=g.p0_mean.mean(), ng=g.size())).reset_index()
    nmax = A[A.ng == N_GRAPHS].groupby(['method', 'sigma']).n_init.max().min()
    A = A[A.n_init <= nmax]
    if A.empty:
        return
    fig, ax, _ = panel()
    ins = ax.inset_axes([0.48, 0.685, 0.505, 0.30])
    cols = [f"C{k}" for k in range(len(sigmas))]
    for m in methods:
        ls, filled = ('-', True) if m == 'ibmf' or len(methods) == 1 else ('--', False)
        for k, s in enumerate(sigmas):
            q = A[(A.method == m) & np.isclose(A.sigma, s)].sort_values('n_init')
            ax.errorbar(q.n_init, q.f0, yerr=q.f0e, marker=MARKERS[k], color=cols[k], ms=5, lw=1.3, capsize=2, ls=ls,
                        mfc=cols[k] if filled else 'white')
        q = A[(A.method == m) & (A.n_init == nmax)].sort_values('sigma')
        ins.plot(q.sigma, q.f0, color='0.35', ls=ls, lw=1.0, zorder=1)
        ins.scatter(q.sigma, q.f0, s=18, marker='o', lw=1.0, edgecolors=cols, facecolors=cols if filled else 'white')
    q = A[(A.method == methods[0]) & (A.n_init == nmax)].sort_values('sigma')
    ins.plot(q.sigma, q.p0, color='0.35', ls=':' if len(methods) > 1 else '--', lw=1.0, zorder=1)
    ins.scatter(q.sigma, q.p0, s=18, marker='o', lw=1.0, edgecolors=cols, facecolors='white')
    ins.text(0.90, 0.80, r"$p_0$", fontsize=10, ha='center')
    ins.text(0.90, 0.16 if 'ode' in methods else 0.21, r"$m=0$", fontsize=9, ha='center')
    ins.set_xlim(0.76, 1.14); ins.set_ylim(0, 0.98)
    ins.set_xticks([0.8, 0.9, 1.0, 1.1]); ins.set_yticks([0, 0.4, 0.8])
    ins.set_xlabel(r"$\sigma$", fontsize=11, labelpad=-1); ins.set_ylabel("fraction", fontsize=9.5, labelpad=2)
    ax.set_xscale('log'); ax.set_xlim(1.6, 1.35 * nmax); ax.set_ylim(0, 0.85)
    h = [Line2D([], [], color=c, marker=MARKERS[k], ms=5, lw=1.3, label=rf"$\sigma={s:.1f}$")
         for k, (c, s) in enumerate(zip(cols, sigmas))]
    ax.add_artist(ax.legend(handles=h, loc='lower left', fontsize=10, frameon=False, ncol=2, columnspacing=1.2,
                            handlelength=1.8, borderaxespad=0.2, labelspacing=0.3))
    if len(methods) > 1:
        h2 = [Line2D([], [], color='k', marker='o', ms=5, lw=1.3, label='IBMF'),
              Line2D([], [], color='k', marker='o', mfc='white', ls='--', ms=5, lw=1.3, label='ODE')]
        ax.legend(handles=h2, loc='lower left', bbox_to_anchor=(0.0, 0.15), fontsize=10, frameon=False, ncol=2,
                  columnspacing=1.2, handlelength=1.8, borderaxespad=0.2)
    ax.set_xlabel("number of runs $k$", fontsize=14); ax.set_ylabel("fraction of frozen sites", fontsize=14)
    ax.set_title(rf"fully connected, $\gamma=1$, $N={N}$" + ("" if len(methods) > 1 else f", {methods[0].upper()}"),
                 fontsize=13)
    fmt(ax); fmt(ins, ts=8.5)
    tag = "" if len(methods) > 1 else f"_{methods[0]}"
    fig.savefig(f"{out}/fig_FC_frozen_ninit{tag}_eps_1p000_N_{N}.pdf"); plt.close(fig)


def frozen_vs_distinct(M, fpid, n_orders=1000, seed=0):
    """mean fraction of sites extinct in the first n distinct fixed points found, n = 1 ... n_fixed, over random orders of
    the runs of one graph. In a random order the fixed points appear as if sorted by Exp(1)/c, c = number of runs that
    reached each one (successive sampling with probability proportional to c)"""
    c = np.bincount(fpid[fpid >= 0], minlength=len(M))
    Z, c = (M == 0)[c > 0], c[c > 0]
    rng = np.random.default_rng(seed)
    f = np.zeros(len(c))
    for _ in range(n_orders):
        f += np.logical_and.accumulate(Z[np.argsort(rng.exponential(size=len(c)) / c)], axis=0).mean(1)
    return f / n_orders


def fig_frozen_nfixed(npz, N, out, methods=('ibmf', 'ode'), sigmas=(0.80, 0.90, 1.00, 1.10), min_graphs=2):
    """analogue of the manuscript figure of the sparse graphs (figure_frozen_ms in process_IBMF_count_fixedpoints.ipynb).
    Main panel: fraction of sites extinct in n distinct fixed points of a graph, vs n, eps = 1, one N; one colour per
    sigma, IBMF filled and ODE open. Mean and standard error over the graphs with at least n fixed points (at least
    min_graphs). Inset: fraction extinct in all the fixed points found (m = 0) and mean fraction p0 of extinct species in a
    fixed point (weighted by the runs), vs sigma"""
    D = np.load(npz)
    fig, ax, _ = panel()
    ins = ax.inset_axes([0.48, 0.685, 0.505, 0.30])
    cols = [f"C{k}" for k in range(len(sigmas))]
    grid = np.array([1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 70, 100, 150, 200])
    nmax = 1
    for m in methods:
        ls, filled = ('-', True) if m == 'ibmf' or len(methods) == 1 else ('--', False)
        f_all, p0 = [], []
        for k, s in enumerate(sigmas):
            pre = f"{m}_{s:.3f}_"
            graphs = sorted(int(x[len(pre):-2]) for x in D.files if x.startswith(pre) and x.endswith('_M'))
            F = [frozen_vs_distinct(D[f"{pre}{g}_M"], D[f"{pre}{g}_fpid"], seed=g) for g in graphs]
            F = [f for f in F if len(f)]
            f_all.append(np.mean([f[-1] for f in F])); p0.append(np.mean([f_p0(D, pre, g) for g in graphs]))
            ng = np.array([sum(len(f) >= n for f in F) for n in grid])
            n = grid[ng >= min_graphs]
            V = [np.array([f[i - 1] for f in F if len(f) >= i]) for i in n]
            y, e = np.array([v.mean() for v in V]), np.array([v.std(ddof=1) / np.sqrt(len(v)) for v in V])
            nmax = max(nmax, n[-1])
            ax.errorbar(n, y, yerr=e, marker=MARKERS[k], color=cols[k], ms=5, lw=1.3, capsize=2, ls=ls,
                        mfc=cols[k] if filled else 'white')
            print(f"{m} sigma={s}: graphs per n {dict(zip(n.tolist(), ng.tolist()))}  frozen {np.round(y, 3)}  "
                  f"sem {np.round(e, 3)}")
        ins.plot(sigmas, f_all, color='0.35', ls=ls, lw=1.0, zorder=1)
        ins.scatter(sigmas, f_all, s=18, marker='o', lw=1.0, edgecolors=cols, facecolors=cols if filled else 'white')
        if m == methods[0]:
            ins.plot(sigmas, p0, color='0.35', ls=':' if len(methods) > 1 else '--', lw=1.0, zorder=1)
            ins.scatter(sigmas, p0, s=18, marker='o', lw=1.0, edgecolors=cols, facecolors='white')
    ins.text(0.90, 0.80, r"$p_0$", fontsize=10, ha='center')
    ins.text(0.90, 0.16 if 'ode' in methods else 0.21, r"$m=0$", fontsize=9, ha='center')
    ins.set_xlim(0.76, 1.14); ins.set_ylim(0, 0.98)
    ins.set_xticks([0.8, 0.9, 1.0, 1.1]); ins.set_yticks([0, 0.4, 0.8])
    ins.set_xlabel(r"$\sigma$", fontsize=11, labelpad=-1); ins.set_ylabel("fraction", fontsize=9.5, labelpad=2)
    ax.set_xscale('log'); ax.set_xlim(0.85, 1.25 * nmax); ax.set_ylim(0, 1.0)
    h = [Line2D([], [], color=c, marker=MARKERS[k], ms=5, lw=1.3, label=rf"$\sigma={s:.1f}$")
         for k, (c, s) in enumerate(zip(cols, sigmas))]
    ax.add_artist(ax.legend(handles=h, loc='lower left', fontsize=10, frameon=False, ncol=2, columnspacing=1.2,
                            handlelength=1.8, borderaxespad=0.2, labelspacing=0.3))
    if len(methods) > 1:
        h2 = [Line2D([], [], color='k', marker='o', ms=5, lw=1.3, label='IBMF'),
              Line2D([], [], color='k', marker='o', mfc='white', ls='--', ms=5, lw=1.3, label='ODE')]
        ax.legend(handles=h2, loc='lower left', bbox_to_anchor=(0.0, 0.15), fontsize=10, frameon=False, ncol=2,
                  columnspacing=1.2, handlelength=1.8, borderaxespad=0.2)
    ax.set_xlabel("number of distinct fixed points $n$", fontsize=14); ax.set_ylabel("fraction of frozen sites", fontsize=14)
    ax.set_title(rf"fully connected, $\gamma=1$, $N={N}$" + ("" if len(methods) > 1 else f", {methods[0].upper()}"),
                 fontsize=13)
    fmt(ax); fmt(ins, ts=8.5)
    tag = "" if len(methods) > 1 else f"_{methods[0]}"
    fig.savefig(f"{out}/fig_FC_frozen_nfixed{tag}_eps_1p000_N_{N}.pdf"); plt.close(fig)


def f_p0(D, pre, g):
    """fraction of extinct species in a fixed point of one graph, mean over the converged runs"""
    fpid = D[f"{pre}{g}_fpid"]
    return (D[f"{pre}{g}_M"] == 0).mean(1)[fpid[fpid >= 0]].mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prep', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--analysis', default=None, help='folder with bifurcation_*.csv.gz (default: --prep)')
    ap.add_argument('--fixedpoints', default=None, help='npz file of prep_FC_export_fixedpoints.py (N = 512)')
    ap.add_argument('--N1', type=int, default=512)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    set_style()
    C = load_counts(a.prep)
    if not C.empty:
        print(C.groupby(['eps', 'method', 'N']).agg(sigmas=('sigma', 'nunique'), graphs=('graph', 'nunique'),
                                                  max_ninit=('n_init', 'max')).to_string())
        fig1(C, a.N1, a.out)
        fig_unbounded(C, a.out)
        fig2(C, a.out)
        for n in (512, 1024):
            fig_nfixed_N(C, n, a.out, smax=SIGMA_MAX_NINIT.get(n))
        fig_frozen(C, a.out)
        for ms in (('ibmf', 'ode'), ('ibmf',), ('ode',)):
            fig_frozen_ninit(C, 512, a.out, methods=ms)
    fig_dmean(a.prep, a.out, analysis=a.analysis)
    if a.fixedpoints:
        for ms in (('ibmf', 'ode'), ('ibmf',), ('ode',)):
            fig_frozen_nfixed(a.fixedpoints, 512, a.out, methods=ms)
    print("figures:", sorted(os.listdir(a.out)))


if __name__ == '__main__':
    main()
