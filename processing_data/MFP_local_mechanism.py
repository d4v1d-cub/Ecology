"""Multiple fixed points produced by a local, link-centred fluctuation of the interactions.

Background: RRG with c = 3 and all a_ij = mu (sigma = 0). Around one link, the interactions are set to
the radial weights s_r that minimise the cost of bringing lambda_min(M) to zero
(RMT_small_sigma.cost_I(-mu, "link"): the same problem as for unbounded growth with mu -> -mu),
with a_ij = a_ji = mu + kappa (s_r - mu). The fixed points n_i = max(0, 1 - sum_j a_ij n_j) are found
by damped iteration from random initial conditions, as in the IBMF runs at zero temperature.
"""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve, eigsh
from scipy.sparse.csgraph import shortest_path
import RMT_small_sigma as S

c = 3


def rrg(N, rng):
    while True:
        st = rng.permutation(np.repeat(np.arange(N), c)).reshape(-1, 2)
        e = np.sort(st, axis=1)
        if np.all(e[:, 0] != e[:, 1]) and len(np.unique(e, axis=0)) == len(e):
            return e


def build(N, mu, kappa, rng, Rmax=6):
    e = rrg(N, rng)
    A = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(N, N))
    A = (A + A.T).tocsr()
    # choose a central link whose neighbourhood is a tree up to distance Rmax
    for k in rng.permutation(len(e)):
        i, j = e[k]
        d = shortest_path(A, indices=[i, j], unweighted=True)
        dist = d.min(0)
        ball = np.where(dist <= Rmax)[0]
        sub = A[ball][:, ball]
        if sub.nnz // 2 == len(ball) - 1:          # tree
            break
    _, s, ok = S.cost_I(-mu, "link")
    a = {}
    rows, cols, vals = [], [], []
    for (p, q) in e:
        r = int(max(dist[p], dist[q])) if (p, q) != (min(i, j), max(i, j)) else 0
        if {p, q} == {i, j}:
            r = 0
        w = mu + kappa * (s[r] - mu) if r < len(s) else mu
        rows += [p, q]; cols += [q, p]; vals += [w, w]
    B = sp.coo_matrix((vals, (rows, cols)), shape=(N, N)).tocsr()
    return B, (i, j), dist


def fixed_points(B, rng, ninit=20, damping=0.2, tol=1e-10, maxiter=20000):
    N = B.shape[0]
    sols = []
    for _ in range(ninit):
        n = rng.random(N)
        for it in range(maxiter):
            new = np.maximum(0.0, 1.0 - B @ n)
            if np.max(np.abs(new - n)) < tol:
                break
            n = (1 - damping) * n + damping * new
        if not any(np.max(np.abs(n - m)) < 1e-6 for m in sols):
            sols.append(n.copy())
    return sols


if __name__ == "__main__":
    rng = np.random.default_rng(4)
    N = 4000
    for mu in (0.1, 0.2, 0.27):
        for kappa in (0.95, 1.05, 1.15):
            B, (i, j), dist = build(N, mu, kappa, np.random.default_rng(1))
            M = sp.identity(N) + B
            lmin = eigsh(M, k=1, which="SA", return_eigenvectors=False)[0]
            nfull = spsolve(M.tocsc(), np.ones(N))
            sols = fixed_points(B, rng)
            near = dist <= 3
            print(f"mu={mu:.2f} kappa={kappa:.2f}  lambda_min(M)={lmin:+.4f}  min n_full={nfull.min():+.3f}"
                  f"  #fixed points={len(sols)}  extinct near centre: "
                  + "; ".join(str(int(np.sum((s_ < 1e-8) & near))) for s_ in sols), flush=True)
