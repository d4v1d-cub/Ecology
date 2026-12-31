"""Infinite-tree thresholds at finite N, from N f(1) = 1, for the figure of the thresholds vs N.

  kind UG : f(1) = fraction of eigenvalues above 1 of the mutualistic part W of J (link weight
            X = u v when u, v > 0, with u, v ~ N(-mu, sigma^2)), RMT_infinite_tree.sample_X;
  kind P  : f_P(1) = fraction of eigenvalues above 1 of the matrix of the loss of the P-property
            (link weight p = a b when p > 0, with a, b ~ N(mu, sigma^2)), RMT_infinite_tree.sample_X_P.
Each computed (sigma, f) gives the point N = 1/f. Same estimator as MFP_P_loss_extend.fraction_stream
(node and link terms of Eq. ftree of the notes, population dynamics for the cavity variables).
The sigma grid spans N ~ 50 to 1e7 around sqrt(I/log N). The number of samples is chosen from a
pilot run so that n f ~ 150 (relative error about 25 percent), between 4e7 and 1.2e9.

Usage: python tree_thresholds_vs_N.py KIND MU      ->  tree_thresholds_vs_N_<KIND>_mu_<MU>.npz
"""
import os
import sys
import time
import numpy as np
import RMT_infinite_tree as T
DATA_DIR = "/run/media/david/Data/Research/Ecology/Results/RMT_asymptotics_RRG"   # data written/read by this script

c = 3
M = 5_000_000
SWEEPS = 30
I_ASYMP = {("UG", 0.0): 1.0, ("UG", 0.12): 1.12 ** 2, ("UG", 0.21): 1.21 ** 2, ("UG", 0.27): 1.27 ** 2,
           ("P", 0.12): 0.595362, ("P", 0.21): 0.325989}


def stream(mu, s, n_eval, rng, sampler, D, B=10_000_000):
    S1 = S2 = 0.0
    n = 0
    while n < n_eval:
        b_ = min(B, n_eval - n)
        acc = np.zeros(b_)
        for _ in range(c):
            acc += sampler(rng, b_, mu, s) / D[rng.integers(0, M, b_)]
        a = (1.0 - acc < 0).astype(float)
        X = sampler(rng, b_, mu, s)
        D1, D2 = D[rng.integers(0, M, b_)], D[rng.integers(0, M, b_)]
        P = D1 * D2
        b = ((D1 > 0) & (D2 > 0) & (X > P)).astype(float) - ((D1 < 0) & (D2 < 0) & (X > P)).astype(float)
        v = a - 0.5 * c * b
        S1 += v.sum()
        S2 += (v * v).sum()
        n += b_
    return S1, S2, n


def main():
    kind, mu = sys.argv[1], float(sys.argv[2])
    sampler = T.sample_X if kind == "UG" else T.sample_X_P
    out = os.path.join(DATA_DIR, f"tree_thresholds_vs_N_{kind}_mu_{mu:.2f}.npz")
    I = I_ASYMP[(kind, mu)]
    lo, hi = 1.03 * np.sqrt(I / np.log(1e7)), 1.45 * np.sqrt(I / np.log(50))
    sig = np.exp(np.linspace(np.log(lo), np.log(hi), 9))
    rng = np.random.default_rng(int(1000 * mu) + (0 if kind == "UG" else 7))
    rows = []
    for s in sig[::-1]:
        t = time.time()
        D = T.population(mu, s, c, 1.0, M, SWEEPS, rng, sampler)
        S1, S2, n = stream(mu, s, 40_000_000, rng, sampler, D)
        f0 = S1 / n
        target = int(np.clip(150 / max(f0, 1e-9), 4e7, 1.2e9))
        if target > n:
            a1, a2, m = stream(mu, s, target - n, rng, sampler, D)
            S1, S2, n = S1 + a1, S2 + a2, n + m
        f = S1 / n
        df = np.sqrt(max(S2 / n - f * f, 0.0) / n)
        rows.append((mu, s, f, df, n))
        print(f"{kind} mu={mu:.2f} sigma={s:.4f} f={f:.3e} +- {df:.1e} n={n:.1e} ({time.time() - t:.0f} s)",
              flush=True)
        r = np.array(rows)
        np.savez(out, mu=r[:, 0], sigma=r[:, 1], f=r[:, 2], df=r[:, 3], n=r[:, 4])


if __name__ == "__main__":
    main()
