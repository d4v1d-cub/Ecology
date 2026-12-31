"""Scan in kappa of the link-centred fluctuation of MFP_local_mechanism.py, for the figure of the appendix.
For each mu and kappa: smallest eigenvalue of M = I + B, smallest component of the solution with full
support M^{-1} 1, and number of distinct fixed points found by the damped iteration from random initial
conditions. Robustness test (mu = 0.27): independent Gaussian noise of standard deviation eta added to
every nonzero element of B, nsamp noise samples per (eta, kappa).
Output: MFP_local_mechanism_scan.npz"""
import sys
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve, eigsh
from multiprocessing import Pool
import MFP_local_mechanism as L
import os
DATA_DIR = "/run/media/david/Data/Research/Ecology/Results/RMT_asymptotics_RRG"   # data written/read by this script

N = 4000
KAPPAS = np.round(np.arange(0.90, 1.3001, 0.01), 3)
KAPPAS_NOISE = np.round(np.arange(0.95, 1.5001, 0.05), 3)
ETAS = (0.01, 0.03, 0.06)
NSAMP = 20


def clean(args):
    mu, kappa = args
    B, _, dist = L.build(N, mu, kappa, np.random.default_rng(1))
    M = (sp.identity(N) + B).tocsc()
    lmin = eigsh(M, k=1, which="SA", return_eigenvectors=False)[0]
    nfull = spsolve(M, np.ones(N))
    sols = L.fixed_points(B, np.random.default_rng(int(1000 * kappa + 7 * mu * 100)), ninit=20)
    return mu, kappa, lmin, nfull.min(), len(sols)


def noisy(args):
    eta, kappa, k = args
    B, _, _ = L.build(N, 0.27, kappa, np.random.default_rng(1))
    rng = np.random.default_rng(10_000 * k + int(100 * eta) + 17)
    B = B.tocoo()
    B = sp.coo_matrix((B.data + eta * rng.standard_normal(B.nnz), (B.row, B.col)), shape=B.shape).tocsr()
    sols = L.fixed_points(B, rng, ninit=20)
    return eta, kappa, k, len(sols)


if __name__ == "__main__":
    jobs = [(mu, k) for mu in (0.1, 0.2, 0.27) for k in KAPPAS]
    njobs = [(eta, k, s) for eta in ETAS for k in KAPPAS_NOISE for s in range(NSAMP)]
    if len(sys.argv) > 1 and sys.argv[1] == "time":
        import time
        t = time.time(); print(clean((0.27, 1.05)), time.time() - t)
        t = time.time(); print(noisy((0.03, 1.05, 0)), time.time() - t)
        sys.exit()
    with Pool(7) as p:
        rc = p.map(clean, jobs)
        print("clean done", flush=True)
        rn = p.map(noisy, njobs)
    np.savez(os.path.join(DATA_DIR, "MFP_local_mechanism_scan.npz"), clean=np.array(rc), noisy=np.array(rn))
    for r in rc:
        print("mu=%.2f kappa=%.2f lmin=%+.4f min nfull=%+.3f nfp=%d" % r)
    rn = np.array(rn)
    for eta in ETAS:
        for k in KAPPAS_NOISE:
            m = (rn[:, 0] == eta) & (rn[:, 1] == k)
            print(f"eta={eta} kappa={k}: samples with >1 fixed point {np.sum(rn[m, 3] > 1)}/{m.sum()}")


def figure(fig_path, path=os.path.join(DATA_DIR, "MFP_local_mechanism_scan.npz")):
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    mpl.rcParams.update({"font.family": "serif", "mathtext.fontset": "stix", "font.size": 11,
                         "xtick.direction": "in", "ytick.direction": "in",
                         "xtick.top": True, "ytick.right": True})
    d = np.load(path)
    rc, rn = d["clean"], d["noisy"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 8.2))
    cols = {0.1: "C0", 0.2: "C1", 0.27: "C3"}
    mks = {0.1: "o", 0.2: "s", 0.27: "^"}
    msz = {0.1: 8, 0.2: 6, 0.27: 4}
    for mu in (0.1, 0.2, 0.27):
        r = rc[(np.abs(rc[:, 0] - mu) < 1e-9) & (np.abs(rc[:, 1] - 1.0) > 1e-9)]
        kw = dict(color=cols[mu], marker=mks[mu], ms=msz[mu], mfc="none", lw=1.0, label=f"$\\mu={mu}$")
        axes[0, 0].plot(r[:, 1], r[:, 2], **kw)
        axes[0, 1].plot(r[:, 1], r[:, 3], **kw)
        axes[1, 0].plot(r[:, 1], r[:, 4], **kw)
    for ax in axes.ravel():
        ax.axvline(1.0, color="0.6", ls=":", lw=1.0)
        ax.set_xlabel(r"$\kappa$")
    axes[0, 0].axhline(0, color="k", lw=0.8)
    axes[0, 0].set_ylabel(r"$\lambda_{\min}(M)$")
    axes[0, 0].set_title(r"(a) smallest eigenvalue of $M$")
    axes[0, 0].legend(loc="upper right", frameon=False, fontsize=10)
    axes[0, 1].set_ylabel(r"$\min_i\,(M^{-1}\mathbf{1})_i$")
    axes[0, 1].set_ylim(0, 0.45)
    axes[0, 1].set_title(r"(b) solution with full support")
    axes[0, 1].legend(loc="lower left", frameon=False, fontsize=10)
    axes[1, 0].set_ylabel("number of fixed points found")
    axes[1, 0].set_ylim(0.5, 2.8)
    axes[1, 0].set_yticks([1, 2])
    axes[1, 0].set_title(r"(c) fixed points of the damped iteration")
    axes[1, 0].legend(loc="upper left", frameon=False, fontsize=10)
    ax = axes[1, 1]
    kk = np.unique(rn[:, 1])
    ax.plot([0.95, 1.0, 1.0, 1.5], [0, 0, 1, 1], "-", color="k", lw=1.2)
    for eta, col, mk in ((0.01, "C2", "o"), (0.03, "C4", "s"), (0.06, "C5", "D")):
        fr = [np.mean(rn[(rn[:, 0] == eta) & (rn[:, 1] == k), 3] > 1) for k in kk]
        ax.plot(kk, fr, marker=mk, color=col, mfc="none", lw=1.0, label=f"$\\eta={eta}$")
    ax.set_ylabel("fraction of samples with two fixed points")
    ax.set_ylim(-0.03, 1.05)
    ax.set_title(r"(d) noise on the couplings, $\mu=0.27$")
    ax.legend(loc="lower right", frameon=False, fontsize=10)
    ax.text(0.45, 0.42, "solid black: without noise", transform=ax.transAxes, va="top", fontsize=10)
    fig.tight_layout()
    fig.savefig(fig_path)
    print("saved", fig_path)
