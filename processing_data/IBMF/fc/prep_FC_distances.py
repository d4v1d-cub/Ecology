#!/usr/bin/env python3
"""Distribution of the distance d = [N^-1 sum_i (m_i^a - m_i^b)^2]^(1/2) between the fixed points reached by pairs of
converged runs on the same graph, fully connected runs, one value of eps and one N (both methods, all sigma found).

For each graph the finished blocks of the complete prefix are merged (fc_common.merge_graph); a pair of distinct fixed
points (k, l) reached by c_k and c_l runs contributes c_k c_l pairs of runs at distance d_kl; pairs of runs that reached
the same fixed point (d ~ 0) are counted separately and excluded from the histogram, as for the sparse graphs.
The histograms pool the graphs, with 1000 bins on [0, d_hi], d_hi = 1.001 x the largest distance found at that
(method, sigma). Per-graph mean and variance of d are kept for error bars.
Output: <out>/distances_eps_<eps>_N_<N>.npz with, for each method and sigma (key prefix '<method>_<sigma>_'):
    edges, hist (number of pairs of runs per bin), same (pairs at the same fixed point), graphs (graph ids),
    g_mean, g_var, g_pairs (per graph: mean and variance of d over the pairs of distinct fixed points, number of pairs),
    n_init (number of runs used per graph).
Usage: python prep_FC_distances.py --eps 1.000 --N 512 [--root ...] [--out ...]
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fc_common import sigmas_done, graphs_done, merge_graph  # noqa: E402

NBINS = 1000


def pair_distances(M, c):
    """distances between all pairs k < l of distinct fixed points, weights c_k c_l"""
    X = M.astype(np.float64)
    sq = (X * X).sum(1)
    D2 = (sq[:, None] + sq[None, :] - 2 * X @ X.T) / X.shape[1]
    iu = np.triu_indices(len(X), 1)
    d = np.sqrt(np.maximum(D2[iu], 0.0))
    w = (c[:, None] * c[None, :])[iu].astype(np.float64)
    return d, w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--eps', required=True)
    ap.add_argument('--N', type=int, required=True)
    ap.add_argument('--root', default=os.path.expandvars("$HOME/Ecology/Results/IBMF/FC_ODE_vs_IBMF"))
    ap.add_argument('--out', default=os.path.expandvars("$HOME/Ecology/Results/IBMF/FC_ODE_vs_IBMF_prep"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fout = f"{a.out}/distances_eps_{a.eps}_N_{a.N}.npz"
    t0 = time.time()
    out = {}
    for sigma in sigmas_done(a.root, a.eps, a.N):
        for method in ('ibmf', 'ode'):
            ds, ws, same, gl, gm, gv, gp, ninit = [], [], [], [], [], [], [], []
            for g in graphs_done(a.root, a.eps, sigma, a.N, method):
                res = merge_graph(a.root, a.eps, sigma, a.N, g, method)
                if res is None:
                    continue
                r = res['runs']
                ids = r['fpid'][r['conv'] & (r['fpid'] >= 0)]
                if len(ids) < 2:
                    continue
                u, c = np.unique(ids, return_counts=True)
                d, w = pair_distances(res['M'][u], c)
                ds.append(d); ws.append(w)
                same.append(float((c * (c - 1) / 2).sum()))
                gl.append(g); ninit.append(len(r['conv'])); gp.append(float(w.sum()))
                if w.sum() > 0:
                    m = np.average(d, weights=w)
                    gm.append(m); gv.append(np.average((d - m) ** 2, weights=w))
                else:
                    gm.append(np.nan); gv.append(np.nan)
            if not ds:
                continue
            d_all, w_all = np.concatenate(ds), np.concatenate(ws)
            d_hi = 1.001 * d_all.max() if len(d_all) else 1.0
            edges = np.linspace(0.0, d_hi, NBINS + 1)
            hist = np.histogram(d_all, bins=edges, weights=w_all)[0]
            key = f"{method}_{float(sigma):.3f}_"
            out.update({key + 'edges': edges, key + 'hist': hist, key + 'same': np.array(same),
                        key + 'graphs': np.array(gl), key + 'g_mean': np.array(gm), key + 'g_var': np.array(gv),
                        key + 'g_pairs': np.array(gp), key + 'n_init': np.array(ninit)})
        print(f"eps={a.eps} N={a.N} sigma={sigma}: done ({time.time() - t0:.0f} s)", flush=True)
    np.savez_compressed(fout, **out)
    print(f"{fout}: {len(out) // 8} (method, sigma) histograms, {time.time() - t0:.0f} s")


if __name__ == '__main__':
    main()
