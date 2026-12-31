"""Dependence of the cavity estimate of f_P(1) on the population size M.
For each test point (mu, sigma) and each M, R independent populations are built (30 sweeps from
Delta = 1) and f_P(1) is estimated from n_eval samples of the node and link terms (streaming).
Population updates are done in chunks so that M = 1e8 fits in memory.
Output: MFP_P_loss_M_check.txt (one line per run: mu sigma M replica f df n seconds)."""
import os
import sys
import time
import numpy as np
from multiprocessing import Pool
import RMT_infinite_tree as T
DATA_DIR = "/run/media/david/Data/Research/Ecology/Results/RMT_asymptotics_RRG"   # data written/read by this script

c = 3
OUT = os.path.join(DATA_DIR, "MFP_P_loss_M_check.txt")
POINTS = {"A": (0.27, 0.1547, 4e7), "B": (0.27, 0.124, 4e8), "C": (0.0, 0.2953, 1.5e8), "D": (0.0, 0.25, 8e8)}
CH = 5_000_000


def population(mu, s, M, sweeps, rng):
    D = np.ones(M)
    for _ in range(sweeps):
        new = np.empty(M)
        for a in range(0, M, CH):
            b = min(M, a + CH)
            acc = np.zeros(b - a)
            for _ in range(c - 1):
                acc += T.sample_X_P(rng, b - a, mu, s) / D[rng.integers(0, M, b - a)]
            new[a:b] = 1.0 - acc
        D = new
    return D


def run(job):
    key, M, rep, seed = job
    mu, s, n_eval = POINTS[key]
    rng = np.random.default_rng(seed)
    t = time.time()
    D = population(mu, s, M, 30, rng)
    S1 = S2 = 0.0
    n = 0
    while n < n_eval:
        acc = np.zeros(CH)
        for _ in range(c):
            acc += T.sample_X_P(rng, CH, mu, s) / D[rng.integers(0, M, CH)]
        a = (1.0 - acc < 0).astype(float)
        X = T.sample_X_P(rng, CH, mu, s)
        D1, D2 = D[rng.integers(0, M, CH)], D[rng.integers(0, M, CH)]
        P = D1 * D2
        bb = ((D1 > 0) & (D2 > 0) & (X > P)).astype(float) - ((D1 < 0) & (D2 < 0) & (X > P)).astype(float)
        v = a - 0.5 * c * bb
        S1 += v.sum()
        S2 += (v * v).sum()
        n += CH
    f = S1 / n
    df = np.sqrt(max(S2 / n - f * f, 0.0) / n)
    line = f"{mu} {s} {M} {rep} {f:.6e} {df:.3e} {n} {time.time() - t:.0f}"
    with open(OUT, "a") as fh:
        fh.write(line + "\n")
    print(key, line, flush=True)
    return line


if __name__ == "__main__":
    which = sys.argv[1]            # "small" or "big"
    ss = np.random.SeedSequence(2026 if which == "small" else 4242)
    if which == "small":
        jobs = [(k, M, r) for M in (100_000, 1_000_000, 5_000_000, 20_000_000)
                for k in ("D", "B", "C", "A") for r in range(4)]
        nproc = 6
    else:
        jobs = [("D", 100_000_000, 0), ("B", 100_000_000, 0), ("D", 100_000_000, 1),
                ("B", 100_000_000, 1), ("C", 100_000_000, 0), ("A", 100_000_000, 0)]
        nproc = 2
    seeds = ss.spawn(len(jobs))
    jobs = [j + (sd,) for j, sd in zip(jobs, seeds)]
    jobs.sort(key=lambda j: -POINTS[j[0]][2] * (1 + j[1] / 2e7))     # longest first
    with Pool(nproc) as pool:
        list(pool.imap_unordered(run, jobs))
