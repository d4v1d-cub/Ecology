"""Fraction f_P of eigenvalues above 1 of the symmetrised same-sign-link matrix on the infinite tree
(loss of the P-property of M = I + B on a tree), for mu = 0 and mu = 0.27, on a grid of sigma.
Output: MFP_P_loss_table.npz (mu, sigma, f, df)."""
import os
import numpy as np
import RMT_infinite_tree as T
DATA_DIR = "/run/media/david/Data/Research/Ecology/Results/RMT_asymptotics_RRG"   # data written/read by this script

OUT = os.path.join(DATA_DIR, "MFP_P_loss_table.npz")
GRID = {0.0: np.exp(np.linspace(np.log(0.24), np.log(0.55), 9)),
        0.27: np.exp(np.linspace(np.log(0.10), np.log(0.32), 9))}

if __name__ == "__main__":
    rng = np.random.default_rng(21)
    rows = []
    for mu, sig in GRID.items():
        for s in sig:
            f, df = T.fraction(mu, s, M=5_000_000, sweeps=30, n_eval=40_000_000, rng=rng, sampler=T.sample_X_P)
            rows.append((mu, s, f, df))
            print(f"mu={mu:.2f} sigma={s:.4f} f_P={f:.3e} +- {df:.1e}", flush=True)
    r = np.array(rows)
    np.savez(OUT, mu=r[:, 0], sigma=r[:, 1], f=r[:, 2], df=r[:, 3])
