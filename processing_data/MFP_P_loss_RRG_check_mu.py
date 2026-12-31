"""Loss of positive definiteness of S = I + C on RRGs at fixed sigma, scanning mu.
C_ij = sign(a_ij) sqrt(a_ij a_ji) on the links with a_ij a_ji > 0, 0 otherwise; a_ij = mu + sigma xi_ij,
with xi_ij independent standard Gaussian variables, fixed for each graph.
For each graph, mu* is the smallest mu >= 0 at which lambda_min(S) < 0 (grid of step 0.01, then bisection).
Usage: python MFP_P_loss_RRG_check_mu.py sigma N ngraphs seed"""
import sys
import numpy as np
from MFP_P_loss_RRG_check import rrg, lmin
import os
DATA_DIR = "/run/media/david/Data/Research/Ecology/Results/RMT_asymptotics_RRG"   # data written/read by this script

if __name__ == "__main__":
    s, N, ng, seed = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    rng = np.random.default_rng(seed)
    grid = np.arange(0.0, 0.6001, 0.01)
    out = []
    for g in range(ng):
        e = rrg(N, rng)
        xi1, xi2 = rng.normal(size=len(e)), rng.normal(size=len(e))
        k = next(i for i, m in enumerate(grid) if lmin(e, xi1, xi2, m, s, N) < 0)
        lo, hi = grid[k - 1], grid[k]
        for _ in range(25):
            m = 0.5 * (lo + hi)
            lo, hi = (lo, m) if lmin(e, xi1, xi2, m, s, N) < 0 else (m, hi)
        out.append(hi)
        print(f"graph {g}: mu* = {hi:.4f}", flush=True)
    out = np.sort(out)
    np.save(os.path.join(DATA_DIR, f"MFP_P_loss_RRG_mu_sigma{s}_N{N}_seed{seed}.npy"), out)
    print(f"sigma={s} N={N} graphs={ng}: median mu*={np.median(out):.4f}  "
          f"quartiles={np.quantile(out, 0.25):.4f}-{np.quantile(out, 0.75):.4f}  range={out[0]:.4f}-{out[-1]:.4f}")
