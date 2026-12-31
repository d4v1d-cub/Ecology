"""Cavity fraction f_P(1) on the infinite tree at sigma = 0.15 on a grid of mu, and the values of mu at
which N f_P(1) = 1 and N f_P(1) = log 2 for N = 1024 (log-linear interpolation in mu).
Output: MFP_P_loss_tree_mu.npz"""
import numpy as np
import RMT_infinite_tree as T
import os
DATA_DIR = "/run/media/david/Data/Research/Ecology/Results/RMT_asymptotics_RRG"   # data written/read by this script

if __name__ == "__main__":
    rng = np.random.default_rng(41)
    s, N = 0.15, 1024
    mus = np.arange(0.26, 0.3401, 0.01)
    rows = []
    for mu in mus:
        f, df = T.fraction(mu, s, M=5_000_000, sweeps=30, n_eval=40_000_000, rng=rng, sampler=T.sample_X_P)
        rows.append((mu, f, df))
        print(f"mu={mu:.3f} f_P={f:.4e} +- {df:.1e}  N f_P={N*f:.3f}", flush=True)
    r = np.array(rows)
    np.savez(os.path.join(DATA_DIR, "MFP_P_loss_tree_mu.npz"), mu=r[:, 0], f=r[:, 1], df=r[:, 2], sigma=s, N=N)
    lf = np.log(N * r[:, 1])
    for target, lab in ((0.0, "N f_P = 1"), (np.log(np.log(2)), "N f_P = log 2")):
        print(lab, "at mu =", np.interp(target, lf, r[:, 0]))
