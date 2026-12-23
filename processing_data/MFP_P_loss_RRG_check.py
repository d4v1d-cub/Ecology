"""Check of the tree threshold for the loss of positive definiteness of S = I + C on RRGs.
C_ij = sign(a_ij) sqrt(a_ij a_ji) on the links with a_ij a_ji > 0, 0 otherwise; a_ij = mu + sigma xi_ij.
For each graph and each realisation of xi, sigma* is the smallest sigma at which lambda_min(S) < 0
(scan on a grid, then bisection). Compare with the cavity solution of N f_P(1) = 1.
Usage: python MFP_P_loss_RRG_check.py mu N ngraphs"""
import sys
import numpy as np

c = 3


def rrg(N, rng):
    while True:
        st = rng.permutation(np.repeat(np.arange(N), c)).reshape(-1, 2)
        e = np.sort(st, axis=1)
        if np.all(e[:, 0] != e[:, 1]) and len(np.unique(e, axis=0)) == len(e):
            return e


def lmin(e, xi1, xi2, mu, s, N):
    a, b = mu + s * xi1, mu + s * xi2
    p = a * b
    w = np.where(p > 0, np.sign(a) * np.sqrt(np.abs(p)), 0.0)
    S = np.eye(N)
    S[e[:, 0], e[:, 1]] = w
    S[e[:, 1], e[:, 0]] = w
    return np.linalg.eigvalsh(S)[0]


if __name__ == "__main__":
    mu, N, ng = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    rng = np.random.default_rng(5)
    grid = np.linspace(0.02, 0.8, 79)
    out = []
    for g in range(ng):
        e = rrg(N, rng)
        xi1, xi2 = rng.normal(size=len(e)), rng.normal(size=len(e))
        k = next(i for i, s in enumerate(grid) if lmin(e, xi1, xi2, mu, s, N) < 0)
        lo, hi = grid[k - 1], grid[k]
        for _ in range(25):
            m = 0.5 * (lo + hi)
            lo, hi = (lo, m) if lmin(e, xi1, xi2, mu, m, N) < 0 else (m, hi)
        out.append(hi)
    out = np.sort(out)
    print(f"mu={mu} N={N} graphs={ng}: median sigma*={np.median(out):.4f}  "
          f"quartiles={np.quantile(out, 0.25):.4f}-{np.quantile(out, 0.75):.4f}  range={out[0]:.4f}-{out[-1]:.4f}")
