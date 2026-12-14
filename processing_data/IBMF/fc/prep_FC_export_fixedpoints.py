#!/usr/bin/env python3
"""Exports the distinct fixed points of the fully connected runs, one value of eps and one N, to a single small file.

For each (method, sigma, graph) the finished blocks of the complete prefix are merged (fc_common.merge_graph).
Output (npz, compressed), keys '<method>_<sigma>_<graph>_<x>':
    x = M       (n_fixed, N) float32, abundances of the distinct fixed points
    x = fpid    (n_runs,) int32, index in M of the fixed point reached by each run, in the order of the initial
                conditions 1, 2, ...; -1 if the run did not converge
Only reads finished blocks: it can run while the simulations continue.
Usage: python prep_FC_export_fixedpoints.py --eps 1.000 --N 512 [--sigmas 0.800 0.900 1.000 1.100] [--root ...] [--out FILE]
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fc_common import graphs_done, merge_graph  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--eps', required=True)
    ap.add_argument('--N', type=int, required=True)
    ap.add_argument('--sigmas', nargs='*', default=['0.800', '0.900', '1.000', '1.100'])
    ap.add_argument('--root', default=os.path.expandvars("$HOME/Ecology/Results/IBMF/FC_ODE_vs_IBMF"))
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    out = a.out or f"fixedpoints_eps_{a.eps}_N_{a.N}.npz"
    data = {}
    for sigma in a.sigmas:
        for method in ('ibmf', 'ode'):
            t0, n, nfp = time.time(), [], []
            for g in graphs_done(a.root, a.eps, sigma, a.N, method):
                res = merge_graph(a.root, a.eps, sigma, a.N, g, method)
                if res is None:
                    continue
                runs = res['runs']
                key = f"{method}_{sigma}_{g}_"
                data[key + 'M'] = res['M'].astype(np.float32)
                data[key + 'fpid'] = np.where(runs['conv'], runs['fpid'], -1).astype(np.int32)
                n.append(len(runs['fpid'])); nfp.append(len(res['M']))
            if n:
                print(f"{method} sigma={sigma}: {len(n)} graphs, runs {min(n)}-{max(n)}, distinct fixed points "
                      f"{min(nfp)}-{max(nfp)} ({time.time() - t0:.0f} s)", flush=True)
    np.savez_compressed(out, **data)
    print(f"written {out} ({os.path.getsize(out) / 1e6:.1f} MB)")


if __name__ == '__main__':
    main()
