"""Exact enumeration of the zero-temperature fixed points (solutions of LCP(-1, M), M = I + B) on small
random regular graphs, to test the index identity  #solutions = 1 + 2 #{solutions with det M_SS < 0}
and to compare with the fixed points found by the damped IBMF iteration from random initial conditions.

For each support S: n_S = M_SS^{-1} 1, feasible if n_S > 0 and (B n)_i >= 1 for i not in S.
A solution is stable (Lotka-Volterra) if the eigenvalues of -diag(n_S) M_SS have negative real parts and
(B n)_i > 1 for i not in S.
"""
import itertools
import numpy as np

c = 3


def rrg_dense(N, rng):
    while True:
        st = rng.permutation(np.repeat(np.arange(N), c)).reshape(-1, 2)
        e = np.sort(st, axis=1)
        if np.all(e[:, 0] != e[:, 1]) and len(np.unique(e, axis=0)) == len(e):
            A = np.zeros((N, N), bool)
            A[e[:, 0], e[:, 1]] = A[e[:, 1], e[:, 0]] = True
            return A


def enumerate_solutions(B, tol=1e-9):
    N = len(B)
    M = np.eye(N) + B
    sols = []
    for mask in range(1, 2 ** N):
        S = np.array([(mask >> k) & 1 for k in range(N)], bool)
        MS = M[np.ix_(S, S)]
        try:
            nS = np.linalg.solve(MS, np.ones(S.sum()))
        except np.linalg.LinAlgError:
            continue
        if np.any(nS <= tol):
            continue
        n = np.zeros(N)
        n[S] = nS
        w = (B @ n)[~S] - 1.0
        if np.any(w < -tol):
            continue
        d = np.linalg.det(MS)
        J = -nS[:, None] * MS
        stable = np.all(np.linalg.eigvals(J).real < 0) and np.all(w > tol)
        sols.append((n, np.sign(d), stable))
    return sols


def iterate(B, rng, ninit=10, damping=0.2, tol=1e-6, maxiter=10000):
    N = len(B)
    found = []
    for _ in range(ninit):
        n = rng.random(N)
        for _ in range(maxiter):
            new = np.maximum(0.0, 1.0 - B @ n)
            if np.max(np.abs(new - n)) < tol:
                break
            n = (1 - damping) * n + damping * new
        if not any(np.max(np.abs(n - m)) < 1e-4 for m in found):
            found.append(n)
    return found


if __name__ == "__main__":
    import sys
    rng = np.random.default_rng(31)
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 14
    for mu, sigmas in ((0.0, (0.4, 0.6)), (0.27, (0.4, 0.6))):
        for s in sigmas:
            stats = {"samples": 0, "index_ok": 0, "odd": 0, "multi": 0, "found_all_stable": 0,
                     "max_sol": 0, "detneg_unstable": 0, "detneg": 0,
                     "rho_lt1": 0, "rho_lt1_index_ok": 0, "rho_gt1_nsol": []}
            for _ in range(60):
                A = rrg_dense(N, rng)
                B = np.where(A, mu + s * rng.standard_normal((N, N)), 0.0)
                sols = enumerate_solutions(B)
                nsol = len(sols)
                idx = sum(d for _, d, _ in sols)
                nst = sum(st for _, _, st in sols)
                found = iterate(B, rng)
                stats["samples"] += 1
                stats["index_ok"] += idx == 1
                stats["odd"] += nsol % 2 == 1
                stats["multi"] += nsol > 1
                stats["max_sol"] = max(stats["max_sol"], nsol)
                stats["found_all_stable"] += len(found) == nst
                stats["detneg"] += sum(d < 0 for _, d, _ in sols)
                stats["detneg_unstable"] += sum((d < 0) and not st for _, d, st in sols)
                # Perron root of J^+, the positive (mutualistic) entries of J = -B
                rho = np.max(np.abs(np.linalg.eigvals(np.maximum(-B, 0.0))))
                if rho < 1:
                    stats["rho_lt1"] += 1
                    stats["rho_lt1_index_ok"] += idx == 1
                else:
                    stats["rho_gt1_nsol"].append((round(rho, 3), nsol, int(idx)))
            print(f"N={N} mu={mu:.2f} sigma={s:.2f}  " + "  ".join(f"{k}={v}" for k, v in stats.items()),
                  flush=True)
