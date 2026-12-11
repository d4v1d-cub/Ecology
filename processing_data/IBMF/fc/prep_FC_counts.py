#!/usr/bin/env python3
"""Per-graph tables of the fully connected runs, for one value of eps and one N (both methods, all sigma found).

For every (method, sigma, graph) the finished blocks are merged (fc_common.merge_graph) and, at each checkpoint
n_init = 2, 4, ..., 32768 covered by the consecutive finished blocks of the graph, the script writes one line with
    n_runs n_conv n_fixed n_div n_fluct n_slow     (counts over the first n_init runs)
    frozen0 frozen1                                 fraction of the sites with abundance exactly 0 (exactly 1) in all
                                                    the distinct fixed points reached by these runs
    p0_mean                                         mean fraction of extinct species in the fixed points reached,
                                                    weighted by the number of runs that reached each of them
n_fluct: runs that neither converged nor diverged (IBMF: no convergence within max_iter sweeps and no unbounded growth;
ODE: no convergence before t_max and no unbounded growth); n_slow: the ODE runs among them with final
max |d ln n/dt| < 1e-3 (slow drift rather than fluctuations).
Output: <out>/counts_eps_<eps>_N_<N>.csv (small: one line per graph and checkpoint).
Usage: python prep_FC_counts.py --eps 1.000 --N 512 [--root ...] [--out ...]
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fc_common import BLOCK, sigmas_done, graphs_done, merge_graph, run_stats  # noqa: E402

CHECKPOINTS = [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768]   # small k: frozen sites among k runs (as Fig. 9b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--eps', required=True)
    ap.add_argument('--N', type=int, required=True)
    ap.add_argument('--root', default=os.path.expandvars("$HOME/Ecology/Results/IBMF/FC_ODE_vs_IBMF"))
    ap.add_argument('--out', default=os.path.expandvars("$HOME/Ecology/Results/IBMF/FC_ODE_vs_IBMF_prep"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fout = f"{a.out}/counts_eps_{a.eps}_N_{a.N}.csv"
    t0 = time.time()
    rows = []
    for sigma in sigmas_done(a.root, a.eps, a.N):
        for method in ('ibmf', 'ode'):
            for g in graphs_done(a.root, a.eps, sigma, a.N, method):
                res = merge_graph(a.root, a.eps, sigma, a.N, g, method)
                if res is None:
                    continue
                runs, M = res['runs'], res['M']
                ext = (M == 0.0)
                one = (M == 1.0)
                for k in CHECKPOINTS:
                    if k > res['n_prefix']:
                        break
                    st = run_stats(runs, k)
                    ids = runs['fpid'][:k]
                    ids = ids[runs['conv'][:k] & (ids >= 0)]
                    if len(ids):
                        u, c = np.unique(ids, return_counts=True)
                        frozen0 = ext[u].all(0).mean()
                        frozen1 = one[u].all(0).mean()
                        p0 = np.average(ext[u].mean(1), weights=c)
                    else:
                        frozen0 = frozen1 = p0 = np.nan
                    rows.append(f"{method},{float(sigma):.3f},{g},{k},{st['n_runs']},{st['n_conv']},{st['n_fixed']},"
                                f"{st['n_div']},{st['n_fluct']},{st['n_slow']},{frozen0:.6f},{frozen1:.6f},{p0:.6f}")
            print(f"eps={a.eps} N={a.N} sigma={sigma}: done ({time.time() - t0:.0f} s)", flush=True)
    with open(fout, 'w') as fh:
        fh.write("# fully connected runs, eps = probability of a symmetric link; counts over the first n_init runs of "
                 "each graph (consecutive finished blocks only)\n")
        fh.write("method,sigma,graph,n_init,n_runs,n_conv,n_fixed,n_div,n_fluct,n_slow,frozen0,frozen1,p0_mean\n")
        fh.write("\n".join(rows) + ("\n" if rows else ""))
    print(f"{fout}: {len(rows)} lines, {time.time() - t0:.0f} s")


if __name__ == '__main__':
    main()
