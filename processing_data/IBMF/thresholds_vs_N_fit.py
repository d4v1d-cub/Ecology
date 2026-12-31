"""Thresholds sigma_c(N) of unbounded growth (UG) and multiple fixed points (MFP) from the counts of
thresholds_vs_N_table.py.

The fraction of graphs with the outcome is fitted, at fixed (mu, N), by a logistic
p(sigma) = 1/(1 + exp(-(sigma - b)/w)) by maximum likelihood of the binomial counts (the points with
fraction 0 or 1 are kept). sigma_c = b, with the standard error from the inverse Hessian of the
log-likelihood. A point is returned only if the data have fractions on both sides of 1/2 or the fitted
b lies within the range of the sigma values.

Outcomes:
  UG  (runs with one initial condition for mu > 0, with ten for mu = 0): 'diverges', plus the runs that
      reach max_iter with a growing maximum abundance (UG = div + grow). Variants for comparison:
      'all_nonconv' = div + grow + bounded + maxiter_old (definition of the summary files), 'div_only'.
  MFP (runs with ten initial conditions): same_fp != 1 (notsame), as in the summary files.
"""
import numpy as np
from scipy.optimize import minimize

TABLE = '/run/media/david/Data/Research/Ecology/Results/IBMF/Summaries_2026-12-30/IBMF_thresholds_vs_N_counts.txt'


def load(path=TABLE):
    return np.loadtxt(path)


def logistic_ml(s, k, n):
    s, k, n = map(np.asarray, (s, k, n))
    k = k.astype(float)
    n = n.astype(float)

    def nll(p):
        b, lw = p
        z = (s - b) / np.exp(lw)
        return -np.sum(k * -np.logaddexp(0, -z) + (n - k) * -np.logaddexp(0, z))

    f = k / n
    b0 = s[np.argmin(abs(f - 0.5))]
    best = None
    for w0 in (0.003, 0.01, 0.03):
        r = minimize(nll, [b0, np.log(w0)], method='Nelder-Mead',
                     options=dict(xatol=1e-8, fatol=1e-10, maxiter=20000))
        if best is None or r.fun < best.fun:
            best = r
    b, lw = best.x
    # numerical Hessian
    h = np.array([1e-5, 1e-4])
    H = np.zeros((2, 2))
    for i in range(2):
        for j in range(2):
            ei, ej = np.eye(2)[i] * h[i], np.eye(2)[j] * h[j]
            H[i, j] = (nll(best.x + ei + ej) - nll(best.x + ei - ej) - nll(best.x - ei + ej)
                       + nll(best.x - ei - ej)) / (4 * h[i] * h[j])
    try:
        cov = np.linalg.inv(H)
        db = np.sqrt(cov[0, 0]) if cov[0, 0] > 0 else np.nan
    except np.linalg.LinAlgError:
        db = np.nan
    return b, db, np.exp(lw)


def counts(d, ninit, mu, kind, variant='default'):
    r = d[(d[:, 0] == ninit) & np.isclose(d[:, 1], mu)]
    out = {}
    for N in np.unique(r[:, 3]):
        q = r[r[:, 3] == N]
        q = q[np.argsort(q[:, 2])]
        n, div, grow, bnd, old, notsame = q[:, 4], q[:, 5], q[:, 6], q[:, 7], q[:, 8], q[:, 9]
        if kind == 'MFP':
            k = notsame
        elif variant == 'all_nonconv':
            k = div + grow + bnd + old
        elif variant == 'div_only':
            k = div
        else:
            k = div + grow
        out[int(N)] = (q[:, 2], k, n)
    return out


def thresholds(mu, kind, variant='default', d=None):
    """Rows (N, sigma_c, error, number of sigma values, graphs per sigma (median))."""
    d = load() if d is None else d
    ninit = 10 if (kind == 'MFP' or mu == 0) else 1
    rows = []
    for N, (s, k, n) in sorted(counts(d, ninit, mu, kind, variant).items()):
        if len(s) < 3:
            continue
        f = k / n
        b, db, w = logistic_ml(s, k, n)
        bracket = (f.min() < 0.5 < f.max())
        if not (bracket or s.min() <= b <= s.max()) or not np.isfinite(db):
            continue
        rows.append((N, b, db, len(s), np.median(n)))
    return np.array(rows)


if __name__ == '__main__':
    d = load()
    for kind, mus in (('MFP', (0.0, 0.12, 0.21, 0.27)), ('UG', (0.0, 0.12, 0.21, 0.27))):
        for mu in mus:
            variants = ('default', 'all_nonconv', 'div_only') if kind == 'UG' else ('default',)
            res = {v: thresholds(mu, kind, v, d) for v in variants}
            print(f'{kind} mu={mu}')
            for row in res['default']:
                N = int(row[0])
                extra = ''
                for v in variants[1:]:
                    rr = res[v][res[v][:, 0] == N] if len(res[v]) else []
                    extra += f'   {v}: ' + (f'{rr[0, 1]:.4f}' if len(rr) else '  --  ')
                print(f'   N={N:8d} sigma_c={row[1]:.4f} +- {row[2]:.4f} (n_sigma={int(row[3])}, '
                      f'graphs~{int(row[4])}) sqrt(logN)*sc={row[1] * np.sqrt(np.log(N)):.3f}{extra}')
            for v in variants[1:]:
                missing = sorted(set(res[v][:, 0].astype(int)) - set(res['default'][:, 0].astype(int))) \
                    if len(res[v]) else []
                if missing:
                    print(f'   only with {v}: N = {missing}')
