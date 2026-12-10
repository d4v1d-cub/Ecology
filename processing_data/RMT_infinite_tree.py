"""Fraction of eigenvalues above lambda of the mutualistic part of J on the infinite c-regular tree.

Couplings u = J_ij, v = J_ji ~ N(-mu, sigma^2). A link is kept if u > 0 and v > 0 (mutualistic in both
directions), with weight X = u v. On a tree J restricted to these links is similar to the symmetric
matrix W with entries sqrt(X). The number of eigenvalues of W above lambda is the number of negative
eigenvalues of M = lambda I - W, obtained from real cavity variables (no imaginary part):

  Delta_{i->j} = lambda - sum_{k in di \\ j} X_ik / Delta_{k->i}            (cavity messages)
  Delta_i      = lambda - sum_{k in di} X_ik / Delta_{k->i}
  f(lambda)    = P(Delta_i < 0) - (c/2) [P(X_ij > Delta_{i->j} Delta_{j->i}, both Delta > 0)
                                        - P(X_ij > Delta_{i->j} Delta_{j->i}, both Delta < 0)]
On a finite tree the same sums over nodes and edges give the number of eigenvalues above lambda
exactly (Sylvester's law of inertia applied to the elimination of the tree towards a node or an edge).

The distribution of Delta_{i->j} is obtained by population dynamics.
"""
import numpy as np


def sample_X(rng, n, mu, s):
    u = rng.normal(-mu, s, n)
    v = rng.normal(-mu, s, n)
    return np.where((u > 0) & (v > 0), u * v, 0.0)


def sample_X_P(rng, n, mu, s):
    """Link weight for the loss of the P-property: p = a_ij a_ji when p > 0, with a ~ N(mu, sigma^2).
    On a tree det M_KK depends only on these products, and links with p < 0 cannot make it negative."""
    a = rng.normal(mu, s, n)
    b = rng.normal(mu, s, n)
    p = a * b
    return np.where(p > 0, p, 0.0)


def population(mu, s, c=3, lam=1.0, M=2_000_000, sweeps=20, rng=None, sampler=None):
    rng = np.random.default_rng() if rng is None else rng
    sample_X = globals()["sample_X"] if sampler is None else sampler
    D = np.full(M, lam)
    for _ in range(sweeps):
        acc = np.zeros(M)
        for _ in range(c - 1):
            acc += sample_X(rng, M, mu, s) / D[rng.integers(0, M, M)]
        D = lam - acc
    return D


def fraction(mu, s, c=3, lam=1.0, M=2_000_000, sweeps=20, n_eval=20_000_000, rng=None, sampler=None):
    """Return (f, standard error) for the fraction of eigenvalues of W above lam, per node."""
    rng = np.random.default_rng() if rng is None else rng
    D = population(mu, s, c, lam, M, sweeps, rng, sampler)
    sample_X = globals()["sample_X"] if sampler is None else sampler
    node, edge, n = 0.0, 0.0, 0
    vals = []
    B = min(M, n_eval)
    while n < n_eval:
        acc = np.zeros(B)
        for _ in range(c):
            acc += sample_X(rng, B, mu, s) / D[rng.integers(0, M, B)]
        a = (lam - acc < 0).astype(float)
        X = sample_X(rng, B, mu, s)
        D1, D2 = D[rng.integers(0, M, B)], D[rng.integers(0, M, B)]
        P = D1 * D2
        b = ((D1 > 0) & (D2 > 0) & (X > P)).astype(float) - ((D1 < 0) & (D2 < 0) & (X > P)).astype(float)
        vals.append(a - 0.5 * c * b)
        n += B
    v = np.concatenate(vals)
    return v.mean(), v.std() / np.sqrt(len(v))
