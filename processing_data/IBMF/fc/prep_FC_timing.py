#!/usr/bin/env python3
"""CPU time of the fully connected runs, from the run logs of all the finished blocks (run_LV_FC.sh).

One line per (method, sigma, N) and type of run (conv = converged, div = diverged, other = neither), with the number of
runs, the CPU time per run (mean, median, 95th percentile, max, in s), the mean number of ODE steps or IBMF sweeps
(column 'steps' of the logs for the ODE, 't_end' = sweeps for IBMF) and, for the ODE, the mean final time.
Reads only the small *_runs.txt files; takes a few minutes at most.
Usage: python prep_FC_timing.py --eps 1.000 [--root <results>] [--out timing_eps_<eps>.csv]
"""
import argparse
import glob
import os
import re

import numpy as np
import pandas as pd

from fc_common import RUN_COLS, sigmas_done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--eps', required=True)
    ap.add_argument('--root', default=os.path.expandvars("$HOME/Ecology/Results/IBMF/FC_ODE_vs_IBMF"))
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    out = a.out or f"timing_eps_{a.eps}.csv"
    rows = []
    for N in (128, 256, 512, 1024):
        for sigma in sigmas_done(a.root, a.eps, N):
            for method in ('ibmf', 'ode'):
                logs = [f for f in glob.glob(f"{a.root}/eps_{a.eps}/sigma_{sigma}/N_{N}/seedgraph_*/{method}/id0_*/*_runs.txt")
                        if os.path.exists(os.path.join(os.path.dirname(f), 'done'))]
                if not logs:
                    continue
                X = np.vstack([np.atleast_2d(np.loadtxt(f, comments='#')) for f in logs])
                conv, div = X[:, RUN_COLS['conv']] > 0, X[:, RUN_COLS['div']] > 0
                for kind, sel in (('conv', conv), ('div', div), ('other', ~conv & ~div)):
                    if not sel.any():
                        continue
                    cpu = X[sel, RUN_COLS['cpu']]
                    steps = X[sel, RUN_COLS['steps'] if method == 'ode' else RUN_COLS['t_end']]
                    rows.append(dict(method=method, sigma=float(sigma), N=N, kind=kind, n_runs=int(sel.sum()),
                                     n_blocks=len(logs), cpu_mean=cpu.mean(), cpu_median=np.median(cpu),
                                     cpu_p95=np.percentile(cpu, 95), cpu_max=cpu.max(), steps_mean=steps.mean(),
                                     t_end_mean=X[sel, RUN_COLS['t_end']].mean() if method == 'ode' else np.nan))
            print(f"N={N} sigma={sigma} done", flush=True)
    df = pd.DataFrame(rows)
    with open(out, 'w') as fh:
        fh.write(f"# CPU time per run (s) of the fully connected runs, eps = {a.eps}, all finished blocks\n")
        df.to_csv(fh, index=False, float_format='%.5g')
    print("written", out)


if __name__ == '__main__':
    main()
