"""Tabulate the fraction f of eigenvalues above 1 of the mutualistic part of J on the infinite tree
(RMT_infinite_tree.py), on a grid of mu and, for each mu, of sigma values that bracket the measured
unbounded-growth thresholds for N = 512 ... 32768.

Output: RMT_infinite_tree_table.npz with arrays mu, sigma, f, df (one row per point).
Usage: python RMT_infinite_tree_table.py [M] [n_eval]
"""
import os
import sys
import time
import numpy as np
from RMT_infinite_tree import fraction
from RMT_restricted_star import read_data
DATA_DIR = "/run/media/david/Data/Research/Ecology/Results/RMT_asymptotics_RRG"   # data written/read by this script

M = int(float(sys.argv[1])) if len(sys.argv) > 1 else 5_000_000
N_EVAL = int(float(sys.argv[2])) if len(sys.argv) > 2 else 40_000_000
OUT = os.path.join(DATA_DIR, "RMT_infinite_tree_table.npz")
MUS = np.round(np.arange(-0.30, 0.3601, 0.06), 3)
N_SIG = 5
SWEEPS = 30


def main():
    data = read_data()
    rows = []
    if os.path.exists(OUT):
        d = np.load(OUT)
        rows = [tuple(r) for r in np.column_stack([d["mu"], d["sigma"], d["f"], d["df"]])]
    done = {(round(r[0], 3), round(r[1], 5)) for r in rows}
    rng = np.random.default_rng(12345)
    for mu in MUS:
        lo = 0.85 * np.interp(mu, data[32768][:, 0], data[32768][:, 1])
        hi = 1.15 * np.interp(mu, data[512][:, 0], data[512][:, 1])
        for s in np.exp(np.linspace(np.log(lo), np.log(hi), N_SIG)):
            if (round(mu, 3), round(s, 5)) in done:
                continue
            t = time.time()
            f, df = fraction(mu, s, M=M, sweeps=SWEEPS, n_eval=N_EVAL, rng=rng)
            rows.append((mu, s, f, df))
            print(f"mu={mu:+.2f} sigma={s:.4f} f={f:.4e} +- {df:.1e}  ({time.time() - t:.0f}s)", flush=True)
            r = np.array(rows)
            np.savez(OUT, mu=r[:, 0], sigma=r[:, 1], f=r[:, 2], df=r[:, 3])


if __name__ == "__main__":
    main()
