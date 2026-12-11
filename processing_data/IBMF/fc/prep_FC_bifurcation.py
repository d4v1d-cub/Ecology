#!/usr/bin/env python3
"""Fixed-point summaries for bifurcation diagrams (y vs sigma) of the fully connected runs, one value of eps and N.

The graph with a given seed has the same Gaussian couplings g_ij at every sigma (a_ij = mu/N + sigma g_ij/sqrt(N)), and
the run with a given seed starts from the same initial condition at every sigma, so the fixed points of one graph can be
followed as sigma varies, as in the bifurcation diagrams of the sparse graphs (there vs mu).
For each (method, sigma, graph), the blocks of the complete prefix are merged (fc_common.merge_graph) and the first
n_init runs are used (graphs with fewer runs are skipped). One row per distinct fixed point reached by a converged run:
    method eps sigma N seedgraph ninitcond fp fraction n_ave n_sq n0 n1 n_ext n_one d_ref h_ref nfp
fraction: fraction of the n_init runs that reached it; n_ave, n_sq: mean of m_i and m_i^2; n0, n1: abundances of
species 0 and 1; n_ext, n_one: number of species with m_i = 0 (m_i = 1); d_ref = [N^-1 sum_i (m_i - m_i^ref)^2]^(1/2),
h_ref = number of species extinct in one of the two and not in the other, with ref = the fixed point reached by the
largest number of runs; nfp: number of distinct fixed points. Same columns as extract_bifurcation_summaries.py.
Usage: python prep_FC_bifurcation.py --eps 1.000 --N 512 [--ninit 1024] [--graphs 1 2 ...] [--root ...] [--out ...]
"""
import argparse
import gzip
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fc_common import sigmas_done, graphs_done, merge_graph  # noqa: E402

COLUMNS = ['method', 'eps', 'sigma', 'N', 'seedgraph', 'ninitcond', 'fp', 'fraction', 'n_ave', 'n_sq', 'n0', 'n1',
           'n_ext', 'n_one', 'd_ref', 'h_ref', 'nfp']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--eps', required=True)
    ap.add_argument('--N', type=int, required=True)
    ap.add_argument('--ninit', type=int, default=1024)
    ap.add_argument('--graphs', type=int, nargs='*', default=None)
    ap.add_argument('--root', default=os.path.expandvars("$HOME/Ecology/Results/IBMF/FC_ODE_vs_IBMF"))
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    out = a.out or f"bifurcation_eps_{a.eps}_N_{a.N}.csv.gz"
    n = 0
    with gzip.open(out, 'wt') as fh:
        fh.write(",".join(COLUMNS) + "\n")
        for sigma in sigmas_done(a.root, a.eps, a.N):
            for method in ('ibmf', 'ode'):
                for g in graphs_done(a.root, a.eps, sigma, a.N, method):
                    if a.graphs and g not in a.graphs:
                        continue
                    res = merge_graph(a.root, a.eps, sigma, a.N, g, method)
                    if res is None or res['n_prefix'] < a.ninit:
                        continue
                    runs, M = res['runs'], res['M'].astype(np.float64)
                    ids = runs['fpid'][:a.ninit]
                    ids = ids[runs['conv'][:a.ninit] & (ids >= 0)]
                    if not len(ids):
                        continue
                    u, c = np.unique(ids, return_counts=True)
                    X = M[u]
                    ref = X[int(c.argmax())]
                    ext = X == 0.0
                    d_ref = np.sqrt(((X - ref) ** 2).mean(1))
                    h_ref = (ext != ext[int(c.argmax())]).sum(1)
                    for k in range(len(u)):
                        x = X[k]
                        fh.write(f"{method},{a.eps},{sigma},{a.N},{g},{a.ninit},{k},{c[k] / a.ninit:.6g},"
                                 f"{x.mean():.8g},{(x * x).mean():.8g},{x[0]:.8g},{x[1]:.8g},{int(ext[k].sum())},"
                                 f"{int((x == 1.0).sum())},{d_ref[k]:.8g},{int(h_ref[k])},{len(u)}\n")
                        n += 1
            print(f"sigma={sigma} done ({n} rows)", flush=True)
    print("written", out)


if __name__ == '__main__':
    main()
