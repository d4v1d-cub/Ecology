"""Extension of MFP_P_loss_table.npz to smaller sigma (larger N), where f_P(1) ~ 1e-6 - 1e-8.
Same estimator as RMT_infinite_tree.fraction (node and link terms of Eq. ftree, link weight
p theta(p)), but accumulated in streaming form so that 1e8 - 1e9 samples fit in memory, and with a
larger population (M = 2e7) to represent the tails of the cavity variables.
Output: MFP_P_loss_table_ext.npz (mu, sigma, f, df, M, n)."""
import os
import sys
import time
import numpy as np
import RMT_infinite_tree as T
DATA_DIR = "/run/media/david/Data/Research/Ecology/Results/RMT_asymptotics_RRG"   # data written/read by this script

OUT = os.path.join(DATA_DIR, "MFP_P_loss_table_ext.npz")
c = 3
# (mu, sigma, n_eval)
RUNS = [(0.27, 0.1337, 2e8), (0.27, 0.124, 2e8), (0.27, 0.115, 3e8), (0.27, 0.107, 6e8),
        (0.0, 0.2662, 2e8), (0.0, 0.25, 2e8), (0.0, 0.235, 6e8)]


def fraction_stream(mu, s, M, sweeps, n_eval, rng, B=10_000_000):
    D = T.population(mu, s, c, 1.0, M, sweeps, rng, T.sample_X_P)
    S1 = S2 = 0.0
    n = 0
    while n < n_eval:
        acc = np.zeros(B)
        for _ in range(c):
            acc += T.sample_X_P(rng, B, mu, s) / D[rng.integers(0, M, B)]
        a = (1.0 - acc < 0).astype(float)
        X = T.sample_X_P(rng, B, mu, s)
        D1, D2 = D[rng.integers(0, M, B)], D[rng.integers(0, M, B)]
        P = D1 * D2
        b = ((D1 > 0) & (D2 > 0) & (X > P)).astype(float) - ((D1 < 0) & (D2 < 0) & (X > P)).astype(float)
        v = a - 0.5 * c * b
        S1 += v.sum()
        S2 += (v * v).sum()
        n += B
    m = S1 / n
    return m, np.sqrt(max(S2 / n - m * m, 0.0) / n), n


if __name__ == "__main__":
    M = int(float(sys.argv[1])) if len(sys.argv) > 1 else 20_000_000
    rng = np.random.default_rng(77)
    rows = []
    for mu, s, ne in RUNS:
        t = time.time()
        f, df, n = fraction_stream(mu, s, M, 30, int(ne), rng)
        rows.append((mu, s, f, df, M, n))
        print(f"mu={mu:.2f} sigma={s:.4f} f_P={f:.3e} +- {df:.1e}  ({time.time() - t:.0f} s)", flush=True)
        r = np.array(rows)
        np.savez(OUT, mu=r[:, 0], sigma=r[:, 1], f=r[:, 2], df=r[:, 3], M=r[:, 4], n=r[:, 5])
