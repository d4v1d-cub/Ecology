"""Counts of outcomes of the T = 0 IBMF runs (eps = 0) per (ninitconds, mu, sigma, N), read from the raw
files in T0, for the thresholds of unbounded growth (UG) and multiple fixed points (MFP) vs N.

Columns of a raw line: iter conv <n> std #unconv #dead seed_graph seed_seq seed_init same_fp elapsed
[max_n max_n_half]. conv is 1 (converged), 0 (max_iter reached) or 'diverges'. For the runs that reach
max_iter, the new program (13 columns) gives the maximum abundance at the end (max_n) and after half of
the iterations (max_n_half): the run is 'growing' if max_n > 1.01 max_n_half, and 'bounded' otherwise.
The old program (11 columns, or nan in columns 12-13) does not distinguish them ('max_iter_old').

Output (text, one row per point):
  ninit mu sigma N n div grow bounded maxiter_old notsame
with notsame the number of graphs with same_fp != 1 (more than one fixed point, divergence or max_iter:
the definition of multiple fixed points of summary_statistics_IBMF_T0_seq_diff_init_conds_RRG.py).
Usage: python thresholds_vs_N_table.py [out]
"""
import os
import re
import sys
from collections import defaultdict

T0 = '/run/media/david/Data/Research/Ecology/Results/IBMF/AllData/PhaseDiagram/T0'
OUT = sys.argv[1] if len(sys.argv) > 1 else \
    '/run/media/david/Data/Research/Ecology/Results/IBMF/Summaries_2026-12-30/IBMF_thresholds_vs_N_counts.txt'
MUS = {'0.000', '-0.000', '0.120', '0.210', '0.270'}
NAME = re.compile(r'^IBMF_seq_RRG_T_0\.000_lambda_0\.000_PD_Lotka_Volterra_final_av0_0\.5_dn_0\.5_ninitconds_(\d+)'
                  r'_tol_1e-6_maxiter_10000_eps_0\.000_mu_([^_]+)_sigma_([^_]+)_N_(\d+)_c_3_damping_0\.2_nseq_1\.txt$')


def main():
    tab = defaultdict(lambda: [0] * 6)
    for fn in os.listdir(T0):
        m = NAME.match(fn)
        if not m or m.group(2) not in MUS:
            continue
        ninit, mu, sigma, N = int(m.group(1)), abs(float(m.group(2))), float(m.group(3)), int(m.group(4))
        t = tab[(ninit, mu, sigma, N)]
        for line in open(os.path.join(T0, fn)):
            x = line.split()
            t[0] += 1
            if x[1] == 'diverges':
                t[1] += 1
            elif x[1] == '0':
                if len(x) == 13 and x[11] != 'nan':
                    t[2 if float(x[11]) > 1.01 * float(x[12]) else 3] += 1
                else:
                    t[4] += 1
            if x[9] != '1':
                t[5] += 1
    with open(OUT, 'x') as f:
        f.write('# ninit mu sigma N n div grow bounded maxiter_old notsame\n')
        for k in sorted(tab):
            f.write(f'{k[0]} {k[1]:.3f} {k[2]:.3f} {k[3]} ' + ' '.join(map(str, tab[k])) + '\n')
    print('rows', len(tab), '->', OUT)


if __name__ == '__main__':
    main()
