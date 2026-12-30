"""Table of the exact enumeration (MFP_enumerate_supports.py, same seed and graphs), restricted to the
graphs with rho(J^+) < 1, with the classification of the solutions with det M_SS < 0.

Jacobian of Eq. (LV) at a solution with support S: block -diag(n_S) M_SS on S, and eigenvalues
-w_i = 1 - (B n)_i for i not in S. A solution is a saddle if the Jacobian has eigenvalues with
positive and with negative real part.
"""
import numpy as np
from MFP_enumerate_supports import rrg_dense, iterate

N = 14


def solutions(B, tol=1e-9):
    M = np.eye(N) + B
    out = []
    for mask in range(1, 2 ** N):
        S = np.array([(mask >> k) & 1 for k in range(N)], bool)
        MS = M[np.ix_(S, S)]
        try:
            nS = np.linalg.solve(MS, np.ones(S.sum()))
        except np.linalg.LinAlgError:
            continue
        if np.any(nS <= tol):
            continue
        n = np.zeros(N); n[S] = nS
        w = (B @ n)[~S] - 1.0
        if np.any(w < -tol):
            continue
        ev = np.r_[np.linalg.eigvals(-nS[:, None] * MS).real, -w]
        out.append((np.sign(np.linalg.det(MS)), ev))
    return out


rng = np.random.default_rng(31)
for mu, sigmas in ((0.0, (0.4, 0.6)), (0.27, (0.4, 0.6))):
    for s in sigmas:
        st = dict(graphs=0, index_ok=0, multi=0, nsol=[], detneg=0, saddle=0, repeller=0,
                  stable_detpos=0, detpos=0, unstable_detpos=0)
        for _ in range(60):
            A = rrg_dense(N, rng)
            B = np.where(A, mu + s * rng.standard_normal((N, N)), 0.0)
            sols = solutions(B)
            iterate(B, rng)                       # keep the random stream of the original script
            rho = np.max(np.abs(np.linalg.eigvals(np.maximum(-B, 0.0))))
            if rho >= 1:
                continue
            st["graphs"] += 1
            st["index_ok"] += sum(d for d, _ in sols) == 1
            st["multi"] += len(sols) > 1
            st["nsol"].append(len(sols))
            for d, ev in sols:
                if d < 0:
                    st["detneg"] += 1
                    st["saddle"] += (ev.max() > 0) and (ev.min() < 0)
                    st["repeller"] += ev.min() > 0
                else:
                    st["detpos"] += 1
                    st["stable_detpos"] += ev.max() < 0
                    if ev.max() >= 0:
                        st["unstable_detpos"] += 1
                        print("   det>0 not stable: largest eigenvalues", np.sort(ev)[-3:], "n_pos", (ev > 0).sum(), "nsol in graph", len(sols))
        st["nsol"] = dict(zip(*np.unique(st["nsol"], return_counts=True)))
        print(f"mu={mu} sigma={s}", st, flush=True)
