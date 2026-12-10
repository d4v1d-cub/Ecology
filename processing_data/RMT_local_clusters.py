"""Tail P(lambda_+ > 1) of the largest eigenvalue with a nonnegative eigenvector for small local
structures of an RRG with connectivity c, couplings u = J_ij, v = J_ji ~ N(-mu, sigma^2).

A link contributes X_+ = u v 1[u > 0, v > 0] (mutualistic in both directions). On a tree the
eigenvalues depend only on these products, and lambda_+^2 is the Perron root of the weighted
adjacency matrix with weights X_+ on the edges, squared roots taken.

  pair:         lambda_+^2 = X_0
  star:         lambda_+^2 = X_1 + ... + X_c
  double star:  two adjacent nodes, central link X_0, c-1 further links each with sums
                A = sum X_j, B = sum X_k; lambda_+^2 is the largest root z of (z-A)(z-B) = X_0 z, so
                lambda_+ > 1  <=>  A > 1 or B > 1 or (A < 1, B < 1, X_0 > (1-A)(1-B)).

Distributions of sums are computed on a lattice of spacing DX, with the point mass of X_+ at 0.
"""
import numpy as np
from scipy.stats import norm

DX, L = 2e-3, 4.0
M = int(round(L / DX))
I1 = int(round(1 / DX))                 # lattice index of x = 1
UQ, WQ = np.polynomial.legendre.leggauss(400)


def survival(y, mu, s):
    """S(y) = P(X_+ > y) for y > 0: integral over u > 0 of p(u) P(v > y/u)."""
    b = max(-mu + 9 * s, 9 * s)
    u = 0.5 * b * (UQ + 1)
    w = 0.5 * b * WQ * norm.pdf(u, -mu, s)
    y = np.atleast_1d(y)
    return (norm.sf(y[:, None] / u[None, :], -mu, s) * w[None, :]).sum(1)


def leaf_lattice(mu, s):
    """Masses of X_+ at lattice points i*DX (cell ((i-1/2)DX, (i+1/2)DX]); last point collects X_+ > L."""
    S = survival((np.arange(M) + 0.5) * DX, mu, s)       # S at the cell boundaries
    m = np.empty(M + 1)
    m[0] = 1.0 - S[0]
    m[1:M] = S[:-1] - S[1:]
    m[M] = S[-1]
    return np.clip(m, 0.0, None)


def tail_of(p):
    """P(sum > 1) from lattice masses (half of the mass at exactly 1)."""
    return p[I1 + 1:].sum() + 0.5 * p[I1]


def tails(mu, s, c=3):
    """Return P(lambda_+ > 1) for (pair, star, double star)."""
    m = leaf_lattice(mu, s)
    pair = survival(1.0, mu, s)[0]
    star = m.copy()
    for _ in range(c - 1):
        star = np.convolve(star, m)
    p_star = tail_of(star)
    a = m.copy()
    for _ in range(c - 2):
        a = np.convolve(a, m)
    q = tail_of(a)
    # A, B < 1: lattice points 0..I1-1 plus half of the point at 1 (counted with q)
    ma = a[:I1].copy()
    xa = np.arange(I1) * DX
    ygrid = np.linspace(0.0, 1.0, 2001)
    Sg = survival(np.maximum(ygrid, 1e-12), mu, s)
    Y = np.outer(1 - xa, 1 - xa)
    SY = np.interp(Y.ravel(), ygrid, Sg).reshape(Y.shape)
    p_double = 2 * q - q ** 2 + ma @ SY @ ma
    return pair, p_star, p_double
